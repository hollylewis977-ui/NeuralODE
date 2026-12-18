# 测试：PureGraphODE、长窗口函数、StatefulStudent，以及几种主线不调用的学生模型。
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from configs.default_config import OBSERVED_END, parse_args
from configs import metrics as evaluation
from models.common import trainer
from configs.data_loader import Scaler
from models.common.graph_ode import coarse_geometry
from models.Pure_ODE.pure_ode import PureGraphODE
from models.surrogates.distillation.stateful_student import StatefulStudent
from models.surrogates.distillation.physical_state_student import (
    ARPhysicalStateStudent, ConvexVoltageJointStateMapStudent, JointStateMapStudent,
    PhysicalStateStudent, RelaxationConcentrationJointStateMapStudent)


def fixture(memory='multi', constraint='none', seed=43):
    torch.manual_seed(seed)
    coords = torch.tensor([[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
    graph = torch.tensor([[0., 1., 0., 0.], [.5, 0., .5, 0.],
                          [0., .5, 0., .5], [0., 0., 1., 0.]]).to_sparse()
    geometry = coarse_geometry(coords.numpy(), graph, bins=2, holes=False)
    model = PureGraphODE(4, len(geometry['counts']) if memory != 'none' else 0,
                         width=8, graph_layers=1, history_steps=3,
                         memory_mode=memory, memory_dim=6, memory_constraint=constraint)
    if memory != 'none':
        model.set_geometry(geometry)
    history = torch.linspace(.1, .8, 40).reshape(1, 5, 4, 2)
    return model, history, coords, graph


class ARPhysicalStateStudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model_fixture(self, calcium_floor=0.):
        from models.AR.ar_ode import ReferenceOperator
        _, history, coords, graph = fixture(memory='none')
        reference = ReferenceOperator(width=8, graph_layers=2, history_steps=3).double().eval()
        with torch.no_grad():
            reference.delta_head[-1].weight.normal_(std=.08)
            reference.delta_head[-1].bias.fill_(.01)
        model = ARPhysicalStateStudent(reference, coords.double(), graph.double(), calcium_floor).eval()
        return reference, model, history.double(), coords.double(), graph.double()

    def test_zero_feedback_copies_all_ar_tensors_and_preserves_original_rollout(self):
        from models.physics.crn_physics import CRNPhysics
        reference, model, history, coords, graph = self.model_fixture()
        self.assertEqual(len(reference.state_dict()), 49)
        self.assertEqual(model.encoder.config(), reference.config())
        for name, value in reference.state_dict().items():
            cloned = model.encoder.state_dict()[name]
            self.assertTrue(torch.equal(cloned, value), name)
            self.assertNotEqual(cloned.data_ptr(), value.data_ptr(), name)
        self.assertTrue(torch.equal(model.q_to_local.weight, torch.zeros_like(model.q_to_local.weight)))
        with patch.object(CRNPhysics, 'forward') as rhs, patch.object(CRNPhysics, 'ionic_step') as ionic, torch.no_grad():
            expected = reference.rollout(history, coords, graph, 9, clamp=True)
            actual = model.rollout(history, coords, graph, 9)
        rhs.assert_not_called()
        ionic.assert_not_called()
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(float(model.regularization()), 0.)

    def test_complete_state_continuation_keeps_last_gru_update(self):
        reference, model, history, coords, graph = self.model_fixture()
        with torch.no_grad():
            initial = model.initial_state(history)
            one, first_field = model.step(initial)
            expected_h = reference.update_memory(initial[0][..., 2:], first_field,
                                                  first_field - model.field(initial[0]))
            self.assertTrue(torch.equal(one[0][..., 2:], expected_h))
            complete, all_fields = model.rollout_state(initial, 9)
            boundary, first = model.rollout_state(initial, 4)
            with patch.object(model, 'initial_state', wraps=model.initial_state) as encode:
                resumed, last = model.rollout_state(boundary, 5)
            encode.assert_not_called()
            self.assertTrue(torch.equal(torch.cat((first, last), 1), all_fields))
            for actual, expected in zip(resumed, complete):
                self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(model.field(complete[0]), all_fields[:, -1]))

    def test_active_q_feedback_changes_fields_memory_and_has_field_gradients(self):
        _, model, history, _, _ = self.model_fixture()
        with torch.no_grad():
            model.q_to_local.weight.normal_(std=.2)
            initial = model.initial_state(history)
        packed, q = (value.detach().requires_grad_(True) for value in initial)
        following, field = model.step((packed, q))
        changed = q.detach().clone()
        changed[..., 0] += .08
        shifted, shifted_field = model.step((packed.detach(), changed))
        self.assertGreater(float((field - shifted_field).abs().max()), 0.)
        self.assertGreater(float((following[0][..., 2:] - shifted[0][..., 2:]).abs().max()), 0.)
        for gradient in torch.autograd.grad(field.square().mean(), (q, model.q_to_local.weight)):
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(float(gradient.abs().sum()), 0.)
        model.train()
        observed = history.clone().requires_grad_(True)
        final, fields = model.rollout_state(model.initial_state(observed), 3, checkpoint_steps=True)
        (fields.square().mean() + (final[1] / model.q_scale).square().mean()).backward()
        self.assertTrue(bool(torch.isfinite(observed.grad).all()))
        self.assertGreater(float(observed.grad.abs().sum()), 0.)
        for prefix in ('q_initial_head.', 'q_path_head.', 'q_to_local.', 'encoder.delta_head.'):
            gradients = [value.grad for name, value in model.named_parameters()
                         if name.startswith(prefix) and value.grad is not None]
            self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients), prefix)
            self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0., prefix)

    def test_positive_floor_control_and_differentiable_path_endpoints(self):
        reference, model, history, coords, graph = self.model_fixture(calcium_floor=.02)
        history[..., 1] = .001
        with torch.no_grad():
            for operator in (reference, model.encoder):
                operator.delta_head[-1].weight.zero_()
                operator.delta_head[-1].bias[1] = -10.
            current, local = history[:, -1], reference.encode_history(history)
            expected = []
            for _ in range(4):
                field = reference.decode_step(current, local, coords, graph).clamp(0., 1.)
                field = torch.cat((field[..., :1], field[..., 1:2].clamp_min(.02)), -1)
                local = reference.update_memory(local, field, field - current)
                current = field
                expected.append(field)
            initial = model.initial_state(history)
            final, fields = model.rollout_state(initial, 4)
            self.assertTrue(torch.equal(fields, torch.stack(expected, 1)))
            self.assertTrue(bool((fields[..., 1] == .02).all()))
            following, next_field = model.step(initial)
            field = model.field(initial[0]) * model.field_scale + model.field_minimum
            physical = torch.cat((field[..., :1], initial[1][..., :17], field[..., 1:2], initial[1][..., 17:]), -1)
            self.assertTrue(torch.equal(model.physical_path(initial, 0.), physical))
            self.assertTrue(torch.equal(model.physical_path(initial, 2.), model.physical_path(following, 0.)))
            self.assertTrue(torch.equal(model.physical_path(initial, 2.)[..., [0, 18]],
                                        next_field * model.field_scale + model.field_minimum))
            for tau in (0., .02, 1.98, 2.):
                path = model.physical_path(initial, tau)
                self.assertTrue(bool((path[..., 18] > 0.).all()))
                self.assertTrue(bool(((path[..., 1:16] >= 0.) & (path[..., 1:16] <= 1.)).all()))
                self.assertTrue(bool((path[..., [16, 17, 19, 20]] > 0.).all()))
        state = tuple(value.detach().requires_grad_(True) for value in initial)
        tau = torch.tensor(1., dtype=torch.float64, requires_grad=True)
        path = model.physical_path(state, tau)
        scales = torch.cat((model.field_scale[:1], model.q_scale[:17], model.field_scale[1:], model.q_scale[17:]))
        for gradient in torch.autograd.grad((path / scales).square().mean(), (*state, tau)):
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_own_checkpoint_reload_retains_full_ar_and_state_without_parent_load(self):
        from models.surrogates.distillation.physical_state_student import load_physical_state_student
        _, model, history, coords, graph = self.model_fixture(calcium_floor=1e-6)
        with torch.no_grad():
            model.q_to_local.weight.normal_(std=.1)
            boundary, first = model.rollout_state(model.initial_state(history), 3)
            final, tail = model.rollout_state(boundary, 4)
        stream = io.BytesIO()
        torch.save({'model_config': model.config(), 'model_state_dict': model.state_dict(),
                    'normalization': Scaler().state_dict(), 'state': boundary}, stream)
        stream.seek(0)
        with patch('torch.load', wraps=torch.load) as loads:
            restored, scaler, saved = load_physical_state_student(stream, 'cpu')
        self.assertEqual(loads.call_count, 1)
        self.assertIs(loads.call_args.args[0], stream)
        self.assertIsInstance(restored, ARPhysicalStateStudent)
        self.assertEqual(restored.config(), model.config())
        self.assertEqual(restored.field_scale.dtype, torch.float64)
        self.assertEqual(scaler.state_dict(), saved['normalization'])
        with torch.no_grad():
            with patch.object(restored, 'initial_state', wraps=restored.initial_state) as encode:
                actual, actual_tail = restored.rollout_state(saved['state'], 4)
            encode.assert_not_called()
            self.assertTrue(torch.equal(actual_tail, tail))
            for actual_part, expected_part in zip(actual, final):
                self.assertTrue(torch.equal(actual_part, expected_part))
            self.assertTrue(torch.equal(restored.rollout(history, coords, graph, 7), torch.cat((first, tail), 1)))

    def test_conditional_gate_hull_closed_form_and_local_prior_head_gradients(self):
        from types import SimpleNamespace
        from models.physics.crn_physics import CRNPhysics, EPS
        from models.surrogates.distillation import train_physical_state_student as entry
        physics, scaler = CRNPhysics().double(), Scaler()
        observed = np.empty((52, 4, 2), dtype=np.float64)
        observed[..., 0], observed[..., 1] = -80., .00012
        hull, admissible = entry.conditional_gate_hull(observed, [50, 51], physics)
        self.assertTrue(admissible)
        state = torch.full((4, 21), .5, dtype=torch.float64)
        state[..., 0], state[..., 18] = -80., .00012
        for index, value in zip((13, 14, 16, 17, 19, 20), (.2, .3, 12., 130., .8, .9)):
            state[..., index] = value
        with torch.no_grad():
            _, _, inf, tau = physics._reaction(state, False, return_kinetics=True)
            gates = list(range(12)) + [14]
            inf, tau = inf[..., gates], tau[..., gates]
            decay = torch.exp(-torch.tensor([100., 102.], dtype=torch.float64)[:, None, None] / (tau[None] + EPS))
            exact = torch.stack((inf[None] * (1. - decay), inf[None] + (1. - inf[None]) * decay), 1)
        np.testing.assert_allclose(hull, exact.numpy(), rtol=0., atol=1e-11)
        _, model, _, _, _ = self.model_fixture()
        model.train()
        model.encoder.requires_grad_(False)
        model.q_to_local.requires_grad_(False)
        before = {name: value.clone() for name, value in model.encoder.state_dict().items()}
        history = torch.from_numpy(scaler.encode(observed[:5].astype(np.float32))).double()[None]
        with patch.object(model, 'step') as step, patch.object(model, '_next_field') as next_field:
            loss, details = entry.gate_prior_objective(model, history, {'prefix_ms': 2}, scaler,
                                                       SimpleNamespace(physics_nodes=4))
            loss.backward()
        step.assert_not_called()
        next_field.assert_not_called()
        self.assertTrue(details['physics_admissible'])
        self.assertEqual(details['last_label_ms'], 4)
        self.assertFalse(details['physics_evaluated'])
        self.assertGreater(float(loss.detach()), 0.)
        self.assertIsNone(model.q_to_local.weight.grad)
        self.assertTrue(torch.equal(model.q_to_local.weight, torch.zeros_like(model.q_to_local.weight)))
        for name, parameter in model.encoder.named_parameters():
            self.assertIsNone(parameter.grad, name)
        for name, value in model.encoder.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        for prefix in ('q_initial_head.', 'q_path_head.'):
            gradients = [value.grad for name, value in model.named_parameters()
                         if name.startswith(prefix) and value.grad is not None]
            self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients), prefix)
            self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0., prefix)

    def test_past21_warm_uses_one_observed_gru_pass_and_never_teacher_forces_q(self):
        from models.surrogates.distillation import train_physical_state_student as entry
        _, model, history, _, _ = self.model_fixture()
        model.train()
        model.encoder.requires_grad_(False)
        model.q_to_local.requires_grad_(False)
        target_q = torch.full((5, 4, 19), .2, dtype=history.dtype)
        target_q[..., 15:] *= model.concentration_scale
        target = {'nodes': torch.arange(4), 'q': target_q}
        before = {name: value.clone() for name, value in model.encoder.state_dict().items()}
        original_predict, trajectory = model.predict_q, []

        def capture(field, local, q, tau):
            following = original_predict(field, local, q, tau)
            trajectory.append((q.detach().clone(), following.detach().clone()))
            return following

        with patch.object(model.encoder, 'encode_history', side_effect=AssertionError), \
             patch.object(model.encoder, 'update_memory', wraps=model.encoder.update_memory) as updates, \
             patch.object(model, 'predict_q', side_effect=capture), \
             patch.object(model, 'step') as step, patch.object(model, 'physical_path') as physical:
            loss, details = entry.past21_objective(model, history, target)
            self.assertEqual(updates.call_count, 5)
            self.assertEqual(len(trajectory), 4)
            for current, previous in zip(trajectory[1:], trajectory[:-1]):
                self.assertTrue(torch.equal(current[0], previous[1]))
            self.assertFalse(torch.equal(trajectory[1][0][0], target_q[1]))
            loss.backward()
        step.assert_not_called()
        physical.assert_not_called()
        first = [pair[0] for pair in trajectory]
        trajectory.clear()
        with patch.object(model, 'predict_q', side_effect=capture):
            entry.past21_objective(model, history, {**target, 'q': target_q * .7})
        for actual, expected in zip((pair[0] for pair in trajectory), first):
            self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(details['q_initial_frames'], 5)
        self.assertEqual(details['q_rollout_steps'], 4)
        self.assertFalse(details['q_teacher_forcing'])
        self.assertFalse(details['physics_evaluated'])
        self.assertTrue(details['losses_finite'] and details['final_state_finite'])
        self.assertIsNone(model.q_to_local.weight.grad)
        for name, parameter in model.encoder.named_parameters():
            self.assertIsNone(parameter.grad, name)
        for name, value in model.encoder.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        for prefix in ('q_initial_head.', 'q_path_head.'):
            gradients = [parameter.grad for name, parameter in model.named_parameters()
                         if name.startswith(prefix) and parameter.grad is not None]
            self.assertTrue(gradients, prefix)
            self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients), prefix)
            self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0., prefix)

    def test_past21_stops_at500_and_joint_loss_reaches_feedback_and_q_heads(self):
        from types import SimpleNamespace
        from models.surrogates.distillation import train_physical_state_student as entry
        _, model, history, _, graph = self.model_fixture()
        model.train()
        past = torch.linspace(.1, .8, 251 * 4 * 2, dtype=history.dtype).reshape(1, 251, 4, 2)
        extended = torch.cat((past, torch.full_like(past[:, :2], float('nan'))), 1)
        target_q = torch.full((251, 4, 19), .2, dtype=history.dtype)
        target_q[..., 15:] *= model.concentration_scale
        target = {'nodes': torch.arange(4), 'q': target_q}
        with torch.no_grad(), patch.object(model.encoder, 'encode_history', side_effect=AssertionError):
            warm_loss, warm = entry.past21_objective(model, extended, target)
        self.assertTrue(bool(torch.isfinite(warm_loss)))
        self.assertEqual(warm['q_initial_frames'], 251)
        self.assertEqual(warm['q_rollout_steps'], 250)
        self.assertEqual(warm['last_label_ms'], 500)
        self.assertFalse(warm['physics_evaluated'])
        with torch.no_grad():
            model.q_to_local.weight.normal_(std=.1)
        options = parse_args(['--model', 'pure', '--supervision-end-ms', '500', '--loss-nodes', '2',
                              '--history-noise', '0'])
        args = SimpleNamespace(physics_nodes=2, physics_anchors=2, physics_weight=.01,
                               q_closure_weight=.01, physics_discretization='exponential-midpoint')
        item = {'prefix_ms': 2, 'physics_end_ms': 500, 'physics_weight': 0.}
        tiny_target = {**target, 'q': target_q[:history.shape[1]]}
        auxiliary_history = history.flip(1) * .8 + .05
        with patch.object(entry, 'micro_map_defect', side_effect=AssertionError), \
             patch.object(entry, 'exponential_midpoint_defect', side_effect=AssertionError), \
             patch.object(entry, 'past21_objective', wraps=entry.past21_objective) as replay:
            loss, details = entry.objective(model, history, item, Scaler(), options, args,
                                             graph, None, past_state_target=tiny_target,
                                             past_state_history=auxiliary_history)
            loss.backward()
        self.assertEqual(replay.call_count, 1)
        self.assertIs(replay.call_args.args[1], auxiliary_history)
        self.assertEqual(details['input_sha256']['past_0_500'], entry.tensor_sha(history))
        auxiliary_sha = entry.tensor_sha(auxiliary_history[:, :, target['nodes']])
        self.assertEqual(details['past_state_replay']['input_sha256']['observed_past'], auxiliary_sha)
        self.assertNotEqual(auxiliary_sha, entry.tensor_sha(history))
        self.assertFalse(details['physics_evaluated'])
        self.assertEqual(details['past_state_weight'], .1)
        self.assertEqual(details['past_state_replay']['q_rollout_steps'], 4)
        self.assertTrue(details['losses_finite'] and details['final_state_finite'])
        self.assertGreater(details['past_field_parameter_gradients']['q_to_local']['norm'], 0.)
        for prefix in ('q_initial_head.', 'q_path_head.', 'q_to_local.'):
            gradients = [parameter.grad for name, parameter in model.named_parameters()
                         if name.startswith(prefix) and parameter.grad is not None]
            self.assertTrue(gradients, prefix)
            self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients), prefix)
            self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0., prefix)


class JointStateMapTests(unittest.TestCase):
    def model_fixture(self):
        from models.AR.ar_ode import ReferenceOperator

        _, history, coords, graph = fixture(memory='none')
        reference = ReferenceOperator(width=8, graph_layers=1, history_steps=3).double().eval()
        initializer = ARPhysicalStateStudent(reference, coords.double(), graph.double()).eval()
        model = JointStateMapStudent(initializer, width=8, graph_layers=1,
                                     freeze_initializer=True).double().eval()
        return model, history.double()

    def test_linear_joint_keeps_original_formula_and_own_reload(self):
        from models.common.graph_ode import graph_mean
        from models.surrogates.distillation.physical_state_student import load_physical_state_student

        model, history = self.model_fixture()
        state = model.initial_state(history)
        with torch.no_grad():
            normalized = (state - model.state_minimum) / model.state_scale
            neighbor = graph_mean(normalized, model.adjacency)
            features = model.state_encoder(torch.cat((normalized, neighbor, neighbor - normalized,
                model.coords[None].expand(state.shape[0], -1, -1)), -1))
            for layer in model.graph_layers:
                features = layer(features, model.adjacency)
            raw = model.map_head(features)
            gates = (1. - raw[..., 16:31].sigmoid()) * state[..., 1:16] + (
                raw[..., 16:31].sigmoid() * raw[..., 1:16].sigmoid())
            expected = torch.cat((state[..., :1] + raw[..., :1] * model.state_scale[:1],
                                  gates, state[..., 16:] * raw[..., 31:36].exp()), -1)
            self.assertTrue(torch.equal(model.step(state)[0], expected))
        stream = io.BytesIO()
        torch.save({'model_config': model.config(), 'model_state_dict': model.state_dict(),
                    'normalization': Scaler().state_dict()}, stream)
        stream.seek(0)
        restored, _, _ = load_physical_state_student(stream, 'cpu')
        self.assertIsInstance(restored, JointStateMapStudent)
        self.assertNotIsInstance(restored, ConvexVoltageJointStateMapStudent)
        self.assertEqual(restored.config(), model.config())
        with torch.no_grad():
            self.assertTrue(torch.equal(restored.step(state)[0], expected))

    def test_convex_conversion_preserves_shared_values_and_q_formula(self):
        parent, history = self.model_fixture()
        model = ConvexVoltageJointStateMapStudent.from_linear(parent)
        converted = model.state_dict()
        for name, value in parent.state_dict().items():
            if name in ('map_head.3.weight', 'map_head.3.bias'):
                self.assertTrue(torch.equal(converted[name], value[1:36]), name)
            elif value.is_sparse:
                self.assertTrue(torch.equal(converted[name].coalesce().indices(), value.coalesce().indices()))
                self.assertTrue(torch.equal(converted[name].coalesce().values(), value.coalesce().values()))
            else:
                self.assertTrue(torch.equal(converted[name], value), name)
        for name, parameter in parent.named_parameters():
            self.assertNotEqual(parameter.data_ptr(), dict(model.named_parameters())[name].data_ptr(), name)
        self.assertTrue(torch.equal(model.voltage_head.weight, torch.zeros_like(model.voltage_head.weight)))
        self.assertEqual(float(model.voltage_head.bias[0]), 0.)
        mixing = -torch.expm1(-2. * torch.nn.functional.softplus(model.voltage_head.bias[1]))
        self.assertAlmostEqual(float(mixing), .1, places=12)
        state = parent.initial_state(history)
        with torch.no_grad():
            raw = model.map_head(model.map_features(state))
            expected_q = torch.cat(((1. - raw[..., 15:30].sigmoid()) * state[..., 1:16]
                + raw[..., 15:30].sigmoid() * raw[..., :15].sigmoid(),
                state[..., 16:] * raw[..., 30:35].exp()), -1)
            following, _ = model.step(state)
            self.assertTrue(torch.equal(following[..., 1:], expected_q))
            torch.testing.assert_close(following[..., 1:], parent.step(state)[0][..., 1:],
                                       rtol=1e-12, atol=1e-12)
            self.assertTrue(bool((following[..., 0] != parent.step(state)[0][..., 0]).any()))

    def test_convex_boundaries_large_logits_and_nonsaturated_gradients(self):
        for dtype in (torch.float32, torch.float64):
            parent, history = self.model_fixture()
            parent, history = parent.to(dtype=dtype), history.to(dtype=dtype)
            model = ConvexVoltageJointStateMapStudent.from_linear(parent)
            initial = parent.initial_state(history).detach()
            initial[..., 0] = initial.new_tensor([-120., 80., -20., 0.])
            with torch.no_grad():
                model.map_head[-1].weight.zero_()
                model.map_head[-1].bias.zero_()
            for target, rate in ((1000., 1000.), (-1000., 1000.),
                                 (1000., -1000.), (-1000., -1000.)):
                with torch.no_grad():
                    model.voltage_head.bias.copy_(initial.new_tensor([target, rate]))
                source = initial.clone().requires_grad_(True)
                state = source
                for _ in range(20):
                    state, _ = model.step(state)
                    self.assertTrue(bool((state[..., 0] >= -120.).all() and (state[..., 0] <= 80.).all()))
                    self.assertEqual(state.dtype, dtype)
                for gradient in torch.autograd.grad(state[..., 0].sum(),
                        (source, model.voltage_head.weight, model.voltage_head.bias)):
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
            with torch.no_grad():
                model.voltage_head.bias.copy_(initial.new_tensor([.3, -1.]))
            source = initial.clone().requires_grad_(True)
            following, _ = model.step(source)
            state_gradient, head_gradient = torch.autograd.grad(following[..., 0].sum(),
                                                              (source, model.voltage_head.bias))
            self.assertTrue(bool((state_gradient[..., 0] > 0).all()))
            self.assertTrue(bool(torch.isfinite(head_gradient).all() and (head_gradient.abs() > 0).all()))

    def test_convex_own_checkpoint_and_complete_state_continuation(self):
        from models.surrogates.distillation.physical_state_student import load_physical_state_student

        parent, history = self.model_fixture()
        model = ConvexVoltageJointStateMapStudent.from_linear(parent, voltage_min=-110., voltage_max=70.)
        with torch.no_grad():
            initial = model.initial_state(history)
            final, all_fields = model.rollout_state(initial, 7)
            middle, first = model.rollout_state(initial, 3)
            split, tail = model.rollout_state(middle, 4)
        self.assertTrue(torch.equal(final, split))
        self.assertTrue(torch.equal(all_fields, torch.cat((first, tail), 1)))
        stream = io.BytesIO()
        torch.save({'model_config': model.config(), 'model_state_dict': model.state_dict(),
                    'normalization': Scaler().state_dict(), 'state': middle,
                    'parent_checkpoint': 'missing_parent.pt'}, stream)
        stream.seek(0)
        with patch.object(torch, 'load', wraps=torch.load) as reader:
            restored, scaler, saved = load_physical_state_student(stream, 'cpu')
        self.assertEqual(reader.call_count, 1)
        self.assertIsInstance(restored, ConvexVoltageJointStateMapStudent)
        self.assertEqual(restored.config(), model.config())
        self.assertEqual(scaler.state_dict(), saved['normalization'])
        with patch.object(restored, 'initial_state', wraps=restored.initial_state) as encode, torch.no_grad():
            actual, actual_tail = restored.rollout_state(saved['state'], 4)
        encode.assert_not_called()
        self.assertTrue(torch.equal(actual, final))
        self.assertTrue(torch.equal(actual_tail, tail))


    def test_relaxation_conversion_shared_voltage_gates_and_legacy_reload(self):
        from models.surrogates.distillation.physical_state_student import load_physical_state_student

        linear, history = self.model_fixture()
        parent = ConvexVoltageJointStateMapStudent.from_linear(linear)
        model = RelaxationConcentrationJointStateMapStudent.from_parent(parent)
        converted = model.state_dict()
        for name, value in parent.state_dict().items():
            if name in ('map_head.3.weight', 'map_head.3.bias'):
                self.assertTrue(torch.equal(converted[name], value[:30]), name)
            elif value.is_sparse:
                self.assertTrue(torch.equal(converted[name].coalesce().indices(), value.coalesce().indices()))
                self.assertTrue(torch.equal(converted[name].coalesce().values(), value.coalesce().values()))
            else:
                self.assertTrue(torch.equal(converted[name], value), name)
        parameters = dict(model.named_parameters())
        for name, parameter in parent.named_parameters():
            self.assertNotEqual(parameter.data_ptr(), parameters[name].data_ptr(), name)
            self.assertEqual(parameter.requires_grad, parameters[name].requires_grad, name)
        self.assertEqual(model.freeze_initializer, parent.freeze_initializer)
        self.assertEqual(model.training, parent.training)
        self.assertTrue(torch.equal(model.concentration_head.weight,
                                    torch.zeros_like(model.concentration_head.weight)))
        torch.testing.assert_close(torch.nn.functional.softplus(model.concentration_head.bias[:5]),
                                   torch.ones(5, dtype=torch.float64), rtol=1e-12, atol=1e-12)
        mixing = -torch.expm1(-2. * torch.nn.functional.softplus(model.concentration_head.bias[5:]))
        torch.testing.assert_close(mixing, mixing.new_full((5,), .1), rtol=1e-12, atol=1e-12)
        with torch.no_grad():
            state = parent.initial_state(history)
            expected = parent.step(state)[0]
            actual = model.step(state)[0]
        self.assertTrue(torch.equal(actual[..., :1], expected[..., :1]))
        torch.testing.assert_close(actual[..., 1:16], expected[..., 1:16], rtol=1e-12, atol=1e-12)
        self.assertTrue(bool((actual[..., 16:] != expected[..., 16:]).any()))
        stream = io.BytesIO()
        torch.save({'model_config': parent.config(), 'model_state_dict': parent.state_dict(),
                    'normalization': Scaler().state_dict()}, stream)
        stream.seek(0)
        restored, _, _ = load_physical_state_student(stream, 'cpu')
        self.assertIs(type(restored), ConvexVoltageJointStateMapStudent)
        with torch.no_grad():
            self.assertTrue(torch.equal(restored.step(state)[0], expected))

    def test_relaxation_analytic_step_gradients_and_extreme_nonnegative(self):
        for dtype in (torch.float32, torch.float64):
            linear, history = self.model_fixture()
            parent = ConvexVoltageJointStateMapStudent.from_linear(linear.to(dtype=dtype))
            model = RelaxationConcentrationJointStateMapStudent.from_parent(parent)
            state = parent.initial_state(history.to(dtype=dtype)).detach()
            scale = model.state_scale[16:]
            state[..., 16:] = 3. * scale
            target = scale.double() * torch.nn.functional.softplus(model.concentration_head.bias[:5].double())
            mixing = -torch.expm1(-2. * torch.nn.functional.softplus(model.concentration_head.bias[5:].double()))
            expected = ((1. - mixing) * state[..., 16:].double() + mixing * target).to(dtype)
            with torch.no_grad():
                actual = model.step(state)[0]
                larger = state.clone()
                larger[..., 16:] = 11. * scale
                second = model.step(larger)[0]
            self.assertTrue(torch.equal(actual[..., 16:], expected))
            torch.testing.assert_close((second[..., 16:].double() - actual[..., 16:].double()) / scale.double(),
                (1. - mixing) * (larger[..., 16:].double() - state[..., 16:].double()) / scale.double(),
                rtol=1e-6, atol=1e-6)
            source = state.clone().requires_grad_(True)
            following, _ = model.step(source)
            gradients = torch.autograd.grad((following[..., 16:] / scale).sum(),
                (source, model.concentration_head.weight, model.concentration_head.bias))
            for gradient in gradients:
                self.assertTrue(bool(torch.isfinite(gradient).all()))
                self.assertGreater(float(gradient.abs().sum()), 0.)
            self.assertTrue(bool((gradients[0][..., 16:] > 0).all()))
            self.assertTrue(bool((gradients[2][:5] > 0).all()))
            self.assertTrue(bool((gradients[2][5:] != 0).all()))
            for target_logit, rate_logit in ((1000., 1000.), (-1000., 1000.),
                                            (1000., -1000.), (-1000., -1000.)):
                with torch.no_grad():
                    model.concentration_head.bias[:5].fill_(target_logit)
                    model.concentration_head.bias[5:].fill_(rate_logit)
                source = state.clone().requires_grad_(True)
                output, _ = model.rollout_state(source, 5)
                self.assertEqual(output.dtype, dtype)
                self.assertTrue(bool(torch.isfinite(output).all()))
                self.assertTrue(bool((output[..., 16:] >= 0).all()))
                for gradient in torch.autograd.grad((output[..., 16:] / scale).sum(),
                        (source, model.concentration_head.weight, model.concentration_head.bias)):
                    self.assertTrue(bool(torch.isfinite(gradient).all()))

    def test_relaxation_complete_Q_and_own_checkpoint(self):
        from models.surrogates.distillation.physical_state_student import load_physical_state_student

        linear, history = self.model_fixture()
        parent = ConvexVoltageJointStateMapStudent.from_linear(linear, voltage_min=-110., voltage_max=70.)
        model = RelaxationConcentrationJointStateMapStudent.from_parent(parent).eval()
        with torch.no_grad():
            initial = model.initial_state(history)
            final, fields = model.rollout_state(initial, 7)
            boundary, first = model.rollout_state(initial, 3)
            split, tail = model.rollout_state(boundary, 4)
        self.assertTrue(torch.equal(final, split))
        self.assertTrue(torch.equal(fields, torch.cat((first, tail), 1)))
        stream = io.BytesIO()
        torch.save({'model_config': model.config(), 'model_state_dict': model.state_dict(),
                    'normalization': Scaler().state_dict(), 'state': boundary,
                    'parent_checkpoint': 'missing_parent.pt'}, stream)
        stream.seek(0)
        with patch.object(torch, 'load', wraps=torch.load) as reader:
            restored, scaler, saved = load_physical_state_student(stream, 'cpu')
        self.assertEqual(reader.call_count, 1)
        self.assertIs(type(restored), RelaxationConcentrationJointStateMapStudent)
        self.assertEqual(restored.config(), model.config())
        self.assertEqual(scaler.state_dict(), saved['normalization'])
        for name, value in model.state_dict().items():
            if value.is_sparse:
                self.assertTrue(torch.equal(value.coalesce().indices(), restored.state_dict()[name].coalesce().indices()))
                self.assertTrue(torch.equal(value.coalesce().values(), restored.state_dict()[name].coalesce().values()))
            else:
                self.assertTrue(torch.equal(value, restored.state_dict()[name]), name)
        with patch.object(restored, 'initial_state', wraps=restored.initial_state) as encode, torch.no_grad():
            actual, actual_fields = restored.rollout_state(saved['state'], 4)
        encode.assert_not_called()
        self.assertTrue(torch.equal(actual, final))
        self.assertTrue(torch.equal(actual_fields, tail))

    def test_relaxation_backward_keeps_initializer_frozen(self):
        linear, history = self.model_fixture()
        parent = ConvexVoltageJointStateMapStudent.from_linear(linear)
        model = RelaxationConcentrationJointStateMapStudent.from_parent(parent).train()
        self.assertFalse(model.history_encoder.training)
        before = {name: value.clone() for name, value in model.state_dict().items()
                  if name.startswith(('history_encoder.', 'q_initial_head.'))}
        state = model.initial_state(history)
        final, _ = model.rollout_state(state, 3, checkpoint_steps=True)
        target = state.detach().clone()
        target[..., 0] += 2.
        target[..., 1:16] = .3
        target[..., 16:] *= 1.1
        ((final - target) / model.state_scale).square().mean().backward()
        for prefix in ('concentration_head.', 'voltage_head.', 'map_head.', 'state_encoder.', 'graph_layers.'):
            gradients = [p.grad for name, p in model.named_parameters()
                         if name.startswith(prefix) and p.grad is not None]
            self.assertTrue(gradients, prefix)
            self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients), prefix)
            self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0., prefix)
        for name, parameter in model.named_parameters():
            if name.startswith(('history_encoder.', 'q_initial_head.')):
                self.assertFalse(parameter.requires_grad, name)
                self.assertIsNone(parameter.grad, name)
        for name, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[name]), name)


class PhysicalStateStudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_path_endpoints_q_feedback_and_full_state_continuation(self):
        from models.physics.crn_physics import CRNPhysics
        for memory in ('multi', 'none'):
            with self.subTest(memory=memory):
                encoder, history, coords, graph = fixture(memory=memory)
                model = PhysicalStateStudent(encoder, coords, graph).eval()
                with patch.object(CRNPhysics, 'forward') as ionic_rhs, \
                     patch.object(CRNPhysics, 'ionic_step') as ionic_step, \
                     patch.object(model.encoder, 'global_state', wraps=model.encoder.global_state) as regional, \
                     patch.object(model.encoder, 'pool', wraps=model.encoder.pool) as pooled, torch.no_grad():
                    initial = model.initial_state(history)
                    field = model.encoder.field(initial[0]) * model.field_scale + model.field_minimum
                    expected = torch.cat((field[..., :1], initial[1][..., :17], field[..., 1:2], initial[1][..., 17:]), -1)
                    torch.testing.assert_close(model.physical_path(initial, 0.), expected, rtol=0, atol=0)
                    next_state, next_field = model.step(initial)
                    physical_next = model.physical_path(initial, 2.)
                    torch.testing.assert_close(physical_next, model.physical_path(next_state, 0.), rtol=0, atol=0)
                    torch.testing.assert_close(physical_next[..., [0, 18]],
                                               next_field * model.field_scale + model.field_minimum, rtol=0, atol=0)
                    for tau in (0., .02, 1.98, 2.):
                        path = model.physical_path(initial, tau)
                        self.assertTrue(bool((path[..., 1:16] >= 0).all() & (path[..., 1:16] <= 1).all()))
                        self.assertTrue(bool((path[..., [16, 17, 18, 19, 20]] >= 0).all()))
                    changed_q = initial[1].clone()
                    changed_q[..., 0] += .03
                    _, changed_field = model.step((initial[0], changed_q))
                    self.assertGreater(float((changed_field - next_field).abs().max()), 0.)
                    complete, fields = model.rollout_state(initial, 5)
                    boundary, first = model.rollout_state(initial, 2)
                    resumed, second = model.rollout_state(boundary, 3)
                    for actual, reference in zip(resumed, complete):
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                    torch.testing.assert_close(torch.cat((first, second), 1), fields, rtol=0, atol=0)
                    torch.testing.assert_close(model.encoder.field(complete[0]), fields[:, -1], rtol=0, atol=0)
                    if memory == 'none':
                        regional.assert_not_called()
                        pooled.assert_not_called()
                ionic_rhs.assert_not_called()
                ionic_step.assert_not_called()

    def test_path_time_and_both_state_inputs_are_differentiable(self):
        for memory in ('multi', 'none'):
            with self.subTest(memory=memory):
                encoder, history, coords, graph = fixture(memory=memory)
                model = PhysicalStateStudent(encoder.double(), coords.double(), graph.double()).eval()
                with torch.no_grad():
                    initial = model.initial_state(history.double())
                state = tuple(value.detach().requires_grad_(True) for value in initial)
                tau = torch.tensor(1.98, dtype=torch.float64, requires_grad=True)
                physical = model.physical_path(state, tau)
                scales = torch.cat((model.field_scale[:1], model.q_scale[:17],
                                    model.field_scale[1:], model.q_scale[17:]))
                gradients = torch.autograd.grad((physical / scales).square().mean(), (*state, tau))
                for gradient in gradients:
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
                    self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_checkpoint_preserves_learned_state_and_history_gradients(self):
        for memory in ('multi', 'none'):
            with self.subTest(memory=memory):
                encoder, history, coords, graph = fixture(memory=memory)
                plain = PhysicalStateStudent(encoder.double(), coords.double(), graph.double()).train()
                checkpointed = copy.deepcopy(plain).train()
                histories = [history.double().clone().requires_grad_(True) for _ in range(2)]
                results = []
                for model, observed, enabled in ((plain, histories[0], False), (checkpointed, histories[1], True)):
                    state, fields = model.rollout_state(model.initial_state(observed), 3, enabled)
                    (fields.square().mean() + state[0].square().mean()
                     + (state[1] / model.q_scale).square().mean()).backward()
                    results.append((state, fields))
                for actual, expected in zip(results[1][0], results[0][0]):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(results[1][1], results[0][1], rtol=0, atol=0)
                parameters = dict(plain.named_parameters())
                for name, parameter in checkpointed.named_parameters():
                    expected = parameters[name].grad
                    if expected is None:
                        self.assertIsNone(parameter.grad, name)
                    else:
                        self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
                        torch.testing.assert_close(parameter.grad, expected, rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(histories[1].grad, histories[0].grad, rtol=1e-10, atol=1e-12)
                for prefix in ('encoder.observation_encoder.', 'encoder.history_cell.', 'q_initial_head.',
                               'q_to_local.', 'path_head.'):
                    gradients = [parameter.grad for name, parameter in plain.named_parameters()
                                 if name.startswith(prefix) and parameter.grad is not None]
                    self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0., prefix)

    def test_micro_map_exact_port_target_and_both_endpoint_gradients(self):
        from models.physics.crn_physics import CRNPhysics, micro_map_defect, norm_scales
        _, _, _, graph = fixture(memory='none')
        lap = (.08 * (graph.to_dense() - torch.eye(4))).to_sparse().coalesce()
        physics = CRNPhysics()
        nodes = torch.tensor([0, 2])
        physical = torch.full((1, 4, 21), .1)
        physical[..., 0] = torch.tensor([-80., -79., -78., -77.])
        physical[..., 16], physical[..., 17], physical[..., 18] = 10., 140., .0001
        physical[..., 19:] = 1.
        with torch.no_grad():
            diffused = (physical[..., 0] + .02 * torch.sparse.mm(lap, physical[..., 0].T).T).clamp(-100., 50.)
            staged = torch.cat((diffused[:, nodes, None], physical[:, nodes, 1:]), -1)
            target = physical.clone()
            target[:, nodes] = physics.ionic_step(staged, .02)
            loss, parts = micro_map_defect(physical, target, nodes, lap, physics)
        self.assertEqual(float(loss), 0.)
        torch.testing.assert_close(parts['component_mse'], torch.zeros(21, dtype=torch.float64), rtol=0, atol=0)
        left = physical.clone().requires_grad_(True)
        right = target.clone()
        right[:, nodes] += 1e-4 * norm_scales(dtype=right.dtype)
        right.requires_grad_(True)
        loss, _ = micro_map_defect(left, right, nodes, lap, physics)
        loss.backward()
        for gradient in (left.grad, right.grad):
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(float(gradient.abs().sum()), 0.)
        self.assertGreater(float(left.grad[0, 1, 0].abs()), 0.)
        torch.testing.assert_close(right.grad[:, [1, 3]], torch.zeros_like(right.grad[:, [1, 3]]), rtol=0, atol=0)

    def test_self_contained_reload_preserves_fields_and_full_state_continuation(self):
        from models.surrogates.distillation.physical_state_student import load_physical_state_student
        for memory in ('multi', 'none'):
            with self.subTest(memory=memory):
                encoder, history, coords, graph = fixture(memory=memory)
                model = PhysicalStateStudent(encoder.double(), coords.double(), graph.double()).eval()
                observed = history.double()
                if memory == 'multi':
                    with torch.no_grad():
                        model.memory_head[-1].bias.fill_(.04)
                        model.context_to_local.weight.fill_(.07)
                with torch.no_grad():
                    boundary, first = model.rollout_state(model.initial_state(observed), 2)
                    expected, tail = model.rollout_state(boundary, 3)
                    complete = model(observed, 5)
                    torch.testing.assert_close(torch.cat((first, tail), 1), complete, rtol=0, atol=0)
                stream = io.BytesIO()
                torch.save({'model_config': model.config(), 'model_state_dict': model.state_dict(),
                            'normalization': Scaler().state_dict(), 'state': boundary, 'last_time_ms': 4.}, stream)
                stream.seek(0)
                with patch('torch.load', wraps=torch.load) as loads:
                    restored, scaler, saved = load_physical_state_student(stream, 'cpu')
                self.assertEqual(loads.call_count, 1)
                self.assertIs(loads.call_args.args[0], stream)
                self.assertEqual(restored.config(), model.config())
                self.assertEqual(scaler.state_dict(), saved['normalization'])
                self.assertEqual(restored.field_scale.dtype, torch.float64)
                with torch.no_grad():
                    torch.testing.assert_close(restored.rollout(observed, coords, graph, 5), complete, rtol=0, atol=0)
                    with patch.object(restored, 'initial_state', wraps=restored.initial_state) as encode:
                        actual, actual_fields = restored.rollout_state(saved['state'], 3)
                    encode.assert_not_called()
                for actual_part, expected_part in zip(actual, expected):
                    torch.testing.assert_close(actual_part, expected_part, rtol=0, atol=0)
                torch.testing.assert_close(actual_fields, tail, rtol=0, atol=0)

    def test_ar_history_transfer_copies_only_eight_tensors_and_keeps_own_reload(self):
        from models.AR.ar_ode import ReferenceOperator
        from models.surrogates.distillation.physical_state_student import load_physical_state_student
        from models.surrogates.distillation import train_physical_state_student as entry
        for memory in ('multi', 'none'):
            with self.subTest(memory=memory):
                encoder, history, coords, graph = fixture(memory=memory)
                model = PhysicalStateStudent(encoder, coords, graph, voltage_update='box').eval()
                before = {name: value.clone() for name, value in model.state_dict().items()}
                torch.manual_seed(812)
                reference = ReferenceOperator(width=8, graph_layers=2)
                with torch.no_grad():
                    for index, parameter in enumerate((*reference.observation_encoder.parameters(),
                                                        *reference.memory_cell.parameters())):
                        parameter.fill_(.01 * (index + 1))
                stream = io.BytesIO()
                with tempfile.TemporaryDirectory() as directory:
                    source = Path(directory) / 'past_ar.pt'
                    torch.save({'model_type': reference.model_type, 'model_config': reference.config(),
                                'model_state_dict': reference.state_dict(), 'normalization': Scaler().state_dict(),
                                'supervision_end_ms': 500., 'epoch': 0, 'best_validation': 0., 'pca': None,
                                'policy': {'range_policy': 'both', 'feedback_clamp': True, 'strict_validation': True},
                                'training_options': {}, 'training_schedule': {}}, source)
                    loaded_reference, metadata = entry.initialize_history_encoder(model, source)
                    mapping = {f'observation_encoder.{suffix}': f'encoder.observation_encoder.{suffix}'
                               for suffix in ('0.weight', '0.bias', '2.weight', '2.bias')}
                    mapping.update({f'memory_cell.{suffix}': f'encoder.history_cell.{suffix}'
                                    for suffix in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')})
                    self.assertEqual(metadata['mapped_tensor_count'], 8)
                    self.assertEqual(metadata['source_state_tensor_count'], 49)
                    self.assertEqual(metadata['mapped_tensors'], mapping)
                    self.assertTrue(all(metadata['checks'].values()))
                    destinations = set(mapping.values())
                    for name, value in model.state_dict().items():
                        if name not in destinations:
                            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
                    for origin, destination in mapping.items():
                        torch.testing.assert_close(model.state_dict()[destination],
                                                   loaded_reference.state_dict()[origin], rtol=0, atol=0)
                        self.assertFalse(torch.equal(model.state_dict()[destination], before[destination]))
                    with torch.no_grad():
                        expected_h = loaded_reference.eval().encode_history(history)
                        initial = model.encoder.initial_state(history)
                        torch.testing.assert_close(initial[:, :4, 2:], expected_h, rtol=0, atol=0)
                        expected = model(history, 3)
                    torch.save({'model_config': model.config(), 'model_state_dict': model.state_dict(),
                                'normalization': Scaler().state_dict()}, stream)
                stream.seek(0)
                with patch('torch.load', wraps=torch.load) as loads:
                    restored, _, _ = load_physical_state_student(stream, 'cpu')
                self.assertEqual(loads.call_count, 1)
                self.assertIs(loads.call_args.args[0], stream)
                with torch.no_grad():
                    torch.testing.assert_close(restored(history, 3), expected, rtol=0, atol=0)

    def test_past_validation_reads_only_observed_window_and_averages_case_prefixes(self):
        from models.surrogates.distillation import train_physical_state_student as entry
        scaler = Scaler()
        field_calls, encode_frames, forecast_steps = [], [], []

        class Batch:
            def __init__(self, name):
                self.name = name

            def fields(self, sample, start, stop):
                field_calls.append((self.name, sample, start, stop))
                values = np.empty((stop - start, 4, 2), dtype=np.float32)
                values[..., 0], values[..., 1] = ((-80., .00012) if sample == 0 else (-70., .00024))
                return values

        class Cache:
            def get(self, path):
                return Batch(Path(path).name)

        class KnownPrediction(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('coords', torch.zeros(4, 2))
                self.register_buffer('adjacency', torch.eye(4).to_sparse())

            def initial_state(self, history):
                encode_frames.append(history.shape[1])
                return history

            def rollout(self, history, coords, adjacency, steps):
                self.initial_state(history)
                forecast_steps.append(steps)
                prefix_index = (history.shape[1] - 1) // 50
                factor = 1 if float(history[0, -1, 0, 0]) < .15 else 3
                voltage, calcium = (-80., .00012) if factor == 1 else (-70., .00024)
                physical = torch.tensor([voltage + 15. * factor * prefix_index,
                                         calcium + .00024 * factor * prefix_index], dtype=torch.float64)
                normalized = ((physical - torch.from_numpy(scaler.minimum).double())
                              / torch.from_numpy(scaler.scale).double())
                return normalized[None, None, None].expand(1, steps, 4, 2).clone()

        cases = [['batch_020.npz', 0], ['batch_021.npz', 1]]
        result = entry.validate_past(KnownPrediction(), Path('/unused'), cases, scaler, 'cpu', Cache())
        self.assertEqual(field_calls, [('batch_020.npz', 0, 0, 251), ('batch_021.npz', 1, 0, 251)])
        self.assertEqual(encode_frames, [51, 101, 151, 51, 101, 151])
        self.assertEqual(forecast_steps, [200, 150, 100, 200, 150, 100])
        self.assertEqual(result['case_prefix_pairs'], 6)
        self.assertEqual(len(result['per_case']), 6)
        self.assertTrue(result['finite'])
        # Six constant physical errors: V=[15,30,45,45,90,135]mV, Ca=16*V nM.
        self.assertAlmostEqual(result['summary']['v_nrmse'], .4, places=7)
        self.assertAlmostEqual(result['summary']['ca_nrmse'], .8, places=7)
        self.assertAlmostEqual(result['summary']['v_rmse_mv'], 60., places=5)
        self.assertAlmostEqual(result['summary']['ca_rmse_nm'], 960., places=4)

    def test_data_only_plan_skips_physics_but_preflight_override_backpropagates_full_future(self):
        from types import SimpleNamespace
        from models.physics.crn_physics import norm_scales
        from models.surrogates.distillation import train_physical_state_student as entry
        encoder, history, coords, graph = fixture(memory='none')
        model = PhysicalStateStudent(encoder, coords, graph, voltage_update='box').train()
        lap = (.08 * (graph.to_dense() - torch.eye(4))).to_sparse().coalesce()
        options = parse_args(['--model', 'pure', '--supervision-end-ms', '500', '--loss-nodes', '2',
                              '--history-noise', '0'])
        args = SimpleNamespace(physics_nodes=2, physics_anchors=2, physics_weight=.01,
                               q_closure_weight=.01, physics_discretization='exponential-midpoint')
        item = {'prefix_ms': 2, 'physics_end_ms': 500, 'physics_weight': 0.}
        with patch.object(entry, 'micro_map_defect', side_effect=AssertionError('data-only invoked CRN defect')) as split, \
             patch.object(entry, 'exponential_midpoint_defect', side_effect=AssertionError('data-only invoked CRN defect')) as exponential:
            loss, details = entry.objective(model, history, item, Scaler(), options, args, lap, None)
        split.assert_not_called()
        exponential.assert_not_called()
        self.assertFalse(details['physics_evaluated'])
        self.assertEqual(details['physics_weight'], 0.)
        self.assertIsNone(details['physics_admissible'])
        self.assertIsNone(details['past_physics_loss'])
        self.assertIsNone(details['future_physics_loss'])
        self.assertTrue(bool(torch.isfinite(loss)))
        original_rollout, captured = entry.physical_rollout, []

        def smooth_defect(left, right, nodes, *unused, **kwargs):
            scaled = right[:, nodes] / norm_scales(right.device, right.dtype)
            component = scaled.square().mean(dim=(0, 1))
            parts = {'field_mse': component[[0, 18]].mean(), 'gate_mse': component[1:16].mean(),
                     'concentration_mse': component[[16, 17, 19, 20]].mean(),
                     'physics_admissible': torch.tensor(True, device=right.device)}
            return parts['field_mse'] + parts['gate_mse'] + parts['concentration_mse'], parts

        def capture_rollout(*arguments, **kwargs):
            result = original_rollout(*arguments, **kwargs)
            captured.append((arguments[2], result[0]))
            return result

        observed = history.clone().requires_grad_(True)
        with patch.object(entry, 'exponential_midpoint_defect', side_effect=smooth_defect), \
             patch.object(entry, 'physical_rollout', side_effect=capture_rollout):
            active_loss, active = entry.objective(model, observed, item, Scaler(), options, args, lap, None,
                                                  end_ms=2000, physics_weight=.01)
        self.assertEqual(active['physics_weight'], .01)
        self.assertTrue(active['physics_evaluated'])
        self.assertTrue(active['physics_admissible'])
        self.assertEqual(active['physics_end_ms'], 2000)
        self.assertEqual([steps for steps, _ in captured], [750])
        final = captured[0][1]
        terminal = model.encoder.field(final[0]).square().mean() + (final[1] / model.q_scale).square().mean()
        gradient = torch.autograd.grad(terminal, observed, retain_graph=True, allow_unused=True)[0]
        self.assertIsNotNone(gradient)
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.)
        with patch.object(entry, 'exponential_midpoint_defect', side_effect=smooth_defect):
            active_loss.backward()
        path_gradients = [parameter.grad for name, parameter in model.named_parameters()
                          if name.startswith('path_head.') and parameter.grad is not None]
        self.assertTrue(path_gradients)
        self.assertTrue(all(bool(torch.isfinite(value).all()) for value in path_gradients))
        self.assertGreater(sum(float(value.abs().sum()) for value in path_gradients), 0.)

    def test_box_voltage_endpoints_boundaries_long_rollout_and_gradients(self):
        for memory in ('multi', 'none'):
            with self.subTest(memory=memory):
                encoder, history, coords, graph = fixture(memory=memory)
                model = PhysicalStateStudent(encoder.double(), coords.double(), graph.double(),
                                             voltage_update='box').eval()
                with torch.no_grad():
                    model.path_head[-1].weight.zero_()
                    model.path_head[-1].bias[0] = .8
                observed = history.double().clone().requires_grad_(True)
                initial = model.initial_state(observed)
                physical_field = model.encoder.field(initial[0]) * model.field_scale + model.field_minimum
                expected = torch.cat((physical_field[..., :1], initial[1][..., :17],
                                      physical_field[..., 1:2], initial[1][..., 17:]), -1)
                torch.testing.assert_close(model.physical_path(initial, 0.), expected, rtol=0, atol=0)
                next_state, next_field = model.step(initial)
                torch.testing.assert_close(model.physical_path(initial, 2.),
                                           model.physical_path(next_state, 0.), rtol=0, atol=0)
                torch.testing.assert_close(model.encoder.field(next_state[0]), next_field, rtol=0, atol=0)
                tau = torch.tensor(1.98, dtype=torch.float64, requires_grad=True)
                gradients = torch.autograd.grad(model.physical_path(initial, tau)[..., 0].mean(),
                                                (observed, tau, model.path_head[-1].bias))
                for gradient in gradients:
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
                    self.assertGreater(float(gradient.abs().sum()), 0.)
                detached = tuple(value.detach() for value in initial)
                for anchor, raw_rate, inward in ((0., .8, True), (1., -.8, True),
                                                 (0., -.8, False), (1., .8, False)):
                    with self.subTest(anchor=anchor, raw_rate=raw_rate):
                        packed = detached[0].clone()
                        packed[:, :model.node_count, 0] = anchor
                        with torch.no_grad():
                            model.path_head[-1].bias[0] = raw_rate
                        state = (packed, detached[1])
                        _, field = model.step(state)
                        voltage = field[..., 0]
                        self.assertTrue(bool(((voltage >= 0.) & (voltage <= 1.)).all()))
                        if inward:
                            self.assertTrue(bool(((voltage > 0.) & (voltage < 1.)).all()))
                            gradient = torch.autograd.grad(voltage.mean(), model.path_head[-1].bias)[0]
                            self.assertTrue(bool(torch.isfinite(gradient).all()))
                            self.assertGreater(float(gradient[0].abs()), 0.)
                        else:
                            torch.testing.assert_close(voltage, torch.full_like(voltage, anchor), rtol=0, atol=0)
                with torch.no_grad():
                    for time in (0., .02, 2., 2000.):
                        voltage = model.physical_path(detached, time)[..., 0]
                        self.assertTrue(bool(((voltage >= -100.) & (voltage <= 50.)).all()))
                    final, fields = model.rollout_state(detached, 750)
                self.assertTrue(bool(((fields[..., 0] >= 0.) & (fields[..., 0] <= 1.)).all()))
                self.assertTrue(all(bool(torch.isfinite(value).all()) for value in final))

    def test_box_mode_and_legacy_linear_checkpoints_reload_without_parent(self):
        from models.surrogates.distillation.physical_state_student import load_physical_state_student
        for memory in ('multi', 'none'):
            with self.subTest(memory=memory):
                encoder, history, coords, graph = fixture(memory=memory)
                original = PhysicalStateStudent(encoder.double(), coords.double(), graph.double()).eval()
                self.assertEqual(original.voltage_update, 'linear')
                with torch.no_grad():
                    original.path_head[-1].weight.zero_()
                    original.path_head[-1].bias[0] = .8
                    linear_fields = original(history.double(), 8)
                self.assertTrue(bool((linear_fields[..., 0] > 1.).any()))
                for mode, legacy_config in (('linear', True), ('linear', False), ('box', False)):
                    with self.subTest(mode=mode, legacy_config=legacy_config):
                        model = copy.deepcopy(original)
                        model.voltage_update = mode
                        with torch.no_grad():
                            boundary, _ = model.rollout_state(model.initial_state(history.double()), 2)
                            expected, tail = model.rollout_state(boundary, 3)
                        config = model.config()
                        self.assertEqual(config['voltage_update'], mode)
                        if legacy_config:
                            config.pop('voltage_update')
                        stream = io.BytesIO()
                        torch.save({'model_config': config, 'model_state_dict': model.state_dict(),
                                    'normalization': Scaler().state_dict(), 'state': boundary}, stream)
                        stream.seek(0)
                        with patch('torch.load', wraps=torch.load) as loads:
                            restored, _, saved = load_physical_state_student(stream, 'cpu')
                        self.assertEqual(loads.call_count, 1)
                        self.assertIs(loads.call_args.args[0], stream)
                        self.assertEqual(restored.voltage_update, mode)
                        self.assertEqual(restored.config()['voltage_update'], mode)
                        self.assertEqual(restored.state_dict().keys(), model.state_dict().keys())
                        with torch.no_grad():
                            actual, fields = restored.rollout_state(saved['state'], 3)
                            if legacy_config:
                                torch.testing.assert_close(restored(history.double(), 8), linear_fields, rtol=0, atol=0)
                        for actual_part, expected_part in zip(actual, expected):
                            torch.testing.assert_close(actual_part, expected_part, rtol=0, atol=0)
                        torch.testing.assert_close(fields, tail, rtol=0, atol=0)

    def test_exponential_midpoint_stiff_gate_target_groups_and_endpoint_neighbors(self):
        from models.physics.crn_physics import CRNPhysics, exponential_midpoint_defect, norm_scales
        _, _, _, graph = fixture(memory='none')
        lap = (.08 * (graph.to_dense() - torch.eye(4))).double().to_sparse().coalesce()
        physics = CRNPhysics()
        nodes, dt = torch.tensor([0, 2]), .02
        physical = torch.full((1, 4, 21), .1, dtype=torch.float64)
        physical[..., 0] = torch.tensor([-100., -99., -98., -97.], dtype=torch.float64)
        physical[..., 1] = .5
        physical[..., 16], physical[..., 17], physical[..., 18] = 10., 140., .0001
        physical[..., 19:] = 1.
        following = physical.clone()
        following[:, nodes] += 1e-4 * norm_scales(dtype=physical.dtype)
        with torch.no_grad():
            target, diagnostics = physics.companion_step(physical[:, nodes], following[:, nodes][..., [0, 18]],
                                                         dt, return_diagnostics=True)
        self.assertTrue(bool(diagnostics['physics_admissible']))
        self.assertTrue(bool(((target[..., 1:16] >= 0.) & (target[..., 1:16] <= 1.)).all()))
        self.assertLess(float(target[0, 0, 1]), .5)
        left, right = physical.clone().requires_grad_(True), following.clone().requires_grad_(True)
        loss, parts = exponential_midpoint_defect(left, right, nodes, lap, physics, dt)
        self.assertEqual(tuple(parts['component_mse'].shape), (21,))
        for key, indices in (('field_mse', [0, 18]), ('gate_mse', list(range(1, 16))),
                             ('concentration_mse', [16, 17, 19, 20])):
            self.assertGreater(float(parts[key]), 0., key)
            torch.testing.assert_close(parts[key], parts['component_mse'][indices].mean(), rtol=0, atol=0)
        expected_gate_mse = ((following[:, nodes, 1:16] - target[..., 1:16]) / dt).square().mean()
        torch.testing.assert_close(parts['gate_mse'], expected_gate_mse, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(loss, parts['field_mse'] + parts['gate_mse'] + parts['concentration_mse'],
                                   rtol=0, atol=0)
        self.assertTrue(bool(parts['physics_admissible']))
        self.assertTrue(bool(parts['finite']))
        self.assertFalse(parts['minimum_tau_plus_eps'].requires_grad)
        loss.backward()
        for gradient in (left.grad, right.grad):
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(float(gradient[:, nodes].abs().sum()), 0.)
            self.assertGreater(float(gradient[0, 1, 0].abs()), 0.)
        torch.testing.assert_close(right.grad[:, [1, 3], 1:], torch.zeros_like(right.grad[:, [1, 3], 1:]),
                                   rtol=0, atol=0)

    def test_training_objective_keeps_actual_future_endpoint_and_encoder_gradients(self):
        from types import SimpleNamespace
        from models.physics.crn_physics import CRNPhysics
        from models.surrogates.distillation import train_physical_state_student as entry
        for memory in ('multi', 'none'):
            with self.subTest(memory=memory):
                encoder, history, coords, graph = fixture(memory=memory)
                model = PhysicalStateStudent(encoder, coords, graph).train()
                physics = CRNPhysics()
                lap = (.08 * (graph.to_dense() - torch.eye(4))).to_sparse().coalesce()
                options = parse_args(['--model', 'pure', '--supervision-end-ms', '500',
                                      '--loss-nodes', '2', '--history-noise', '0'])
                args = SimpleNamespace(physics_nodes=2, physics_anchors=2, physics_weight=1e-4,
                                       q_closure_weight=.01, physics_discretization='rk4-split')
                item = {'prefix_ms': 2, 'physics_end_ms': 504}
                actual, _ = model.rollout_state(model.initial_state(history), 2)
                field = model.encoder.field(actual[0]) * model.field_scale + model.field_minimum
                expected = torch.cat((field[..., :1], actual[1][..., :17],
                                      field[..., 1:2], actual[1][..., 17:]), -1).detach()
                original_path, original_defect = model.physical_path, entry.micro_map_defect
                offset = expected.new_zeros(21)
                offset[0] = .25
                rights = []

                def biased_auxiliary_path(state, tau):
                    value = original_path(state, tau)
                    return value + offset if tau == 2. else value

                def capture_defect(left, right, *arguments, **kwargs):
                    rights.append(right.detach().clone())
                    return original_defect(left, right, *arguments, **kwargs)

                with patch.object(model, 'physical_path', side_effect=biased_auxiliary_path), \
                     patch.object(entry, 'micro_map_defect', side_effect=capture_defect):
                    loss, details = entry.objective(model, history, item, Scaler(), options, args, lap, physics)
                self.assertEqual(details['past_anchor_steps'], [0, 1, 2])
                self.assertEqual(details['future_anchor_steps'], [0, 1])
                self.assertEqual(details['future_taus_ms'][-1], 1.98)
                self.assertEqual(len(rights), 5)
                torch.testing.assert_close(rights[-1], expected, rtol=0, atol=0)
                self.assertFalse(torch.equal(rights[-1], expected + offset))
                self.assertTrue(details['final_state_finite'])
                self.assertTrue(bool(torch.isfinite(loss)))
                loss.backward()
                for prefix in ('encoder.observation_encoder.', 'encoder.history_cell.',
                               'q_initial_head.', 'path_head.'):
                    gradients = [parameter.grad for name, parameter in model.named_parameters()
                                 if name.startswith(prefix) and parameter.grad is not None]
                    self.assertTrue(gradients, prefix)
                    self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients), prefix)
                    self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0., prefix)


class PureODETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_stateful_student_clones_own_teacher_and_continues_full_state(self):
        for memory, seed in (('multi', 43), ('none', 47)):
            with self.subTest(memory=memory):
                teacher, history, coords, graph = fixture(memory=memory, seed=seed)
                before = {name: value.clone() for name, value in teacher.state_dict().items()}
                student = StatefulStudent(teacher, coords, graph).eval()
                self.assertIsNot(student.encoder, teacher)
                for name, value in student.encoder.state_dict().items():
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)
                self.assertNotEqual(student.encoder.observation_encoder[0].weight.data_ptr(),
                                    teacher.observation_encoder[0].weight.data_ptr())
                self.assertNotEqual(student.state_encoder[0].weight.data_ptr(), teacher.state_encoder[0].weight.data_ptr())
                if memory == 'multi':
                    with torch.no_grad():
                        student.context_to_local.weight.fill_(.07)
                        student.memory_head[-1].bias.fill_(.04)
                else:
                    self.assertFalse(hasattr(student, 'memory_head'))
                    self.assertFalse(hasattr(student, 'context_to_local'))
                    self.assertFalse(hasattr(student.encoder, 'region_coords'))
                with patch.object(student.encoder, 'global_state', wraps=student.encoder.global_state) as regional, \
                     patch.object(student.encoder, 'pool', wraps=student.encoder.pool) as pooled:
                    with torch.no_grad():
                        initial = student.initial_state(history)
                        complete, dense = student.rollout_state(initial, 3)
                        for split in (1, 2):
                            boundary, first = student.rollout_state(initial, split)
                            resumed, second = student.rollout_state(boundary, 3 - split)
                            torch.testing.assert_close(resumed, complete, rtol=0, atol=0)
                            torch.testing.assert_close(torch.cat((first, second), dim=1), dense, rtol=0, atol=0)
                        torch.testing.assert_close(student.encoder.field(complete), dense[:, -1], rtol=0, atol=0)
                    if memory == 'none':
                        regional.assert_not_called()
                        pooled.assert_not_called()
                        self.assertEqual(tuple(complete.shape), (1, 4, 10))
                for name, value in teacher.state_dict().items():
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)
                self.assertTrue(teacher.training)

    def test_stateful_student_checkpoint_matches_forward_and_history_gradients(self):
        for memory, seed in (('multi', 43), ('none', 47)):
            with self.subTest(memory=memory):
                teacher, history, coords, graph = fixture(memory=memory, seed=seed)
                plain = StatefulStudent(teacher.double(), coords.double(), graph.double()).train()
                checkpointed = copy.deepcopy(plain).train()
                histories = [history.double().clone().requires_grad_(True) for _ in range(2)]
                results = []
                for student, observed, use_checkpoint in ((plain, histories[0], False),
                                                           (checkpointed, histories[1], True)):
                    final, fields = student.rollout_state(student.initial_state(observed), 3,
                                                          checkpoint_steps=use_checkpoint)
                    loss = fields.square().mean() + final[:, :student.node_count, 2:].square().mean()
                    if memory == 'multi':
                        loss = loss + student.encoder.global_state(final).square().mean()
                    loss.backward()
                    results.append((final, fields))
                for actual, expected in zip(results[1], results[0]):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                expected_gradients = dict(plain.named_parameters())
                for name, parameter in checkpointed.named_parameters():
                    expected = expected_gradients[name].grad
                    if expected is None:
                        self.assertIsNone(parameter.grad, name)
                    else:
                        self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
                        torch.testing.assert_close(parameter.grad, expected, rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(histories[1].grad, histories[0].grad, rtol=1e-10, atol=1e-12)
                self.assertGreater(float(histories[0].grad.abs().sum()), 0.)
                for prefix in ('encoder.observation_encoder.', 'encoder.history_cell.'):
                    gradients = [parameter.grad for name, parameter in plain.named_parameters()
                                 if name.startswith(prefix)]
                    self.assertTrue(all(value is not None and bool(torch.isfinite(value).all()) for value in gradients))
                    self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0., prefix)
                unused = ('encoder.state_encoder.', 'encoder.graph_layers.', 'encoder.field_head.',
                          'encoder.hidden_head.', 'encoder.context_to_local.')
                for name, parameter in plain.named_parameters():
                    if name.startswith(unused):
                        self.assertFalse(parameter.requires_grad, name)
                        self.assertIsNone(parameter.grad, name)
                self.assertGreater(float(plain.field_head[-1].weight.grad.abs().sum()), 0.)
                self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))

    def test_stateful_student_state_dict_reload_preserves_two_macro_continuation(self):
        for memory, seed in (('multi', 43), ('none', 47)):
            with self.subTest(memory=memory):
                teacher, history, coords, graph = fixture(memory=memory, seed=seed)
                student = StatefulStudent(teacher, coords, graph).eval()
                if memory == 'multi':
                    with torch.no_grad():
                        student.context_to_local.weight.fill_(.07)
                        student.memory_head[-1].bias.fill_(.04)
                with torch.no_grad():
                    boundary, _ = student.rollout_state(student.initial_state(history), 1)
                    expected_state, expected_fields = student.rollout_state(boundary, 2)
                stream = io.BytesIO()
                torch.save({'model_state_dict': student.state_dict(), 'state': boundary,
                            'model_config': student.config(), 'normalization': Scaler().state_dict()}, stream)
                stream.seek(0)
                saved = torch.load(stream, map_location='cpu', weights_only=False)
                from models.surrogates.distillation.stateful_student import load_stateful_student
                stream.seek(0)
                restored, scaler, _ = load_stateful_student(stream, 'cpu')
                self.assertEqual(restored.config(), saved['model_config'])
                self.assertEqual(scaler.state_dict(), saved['normalization'])
                with torch.no_grad():
                    actual_state, actual_fields = restored.rollout_state(saved['state'], 2)
                torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)
                torch.testing.assert_close(actual_fields, expected_fields, rtol=0, atol=0)
                torch.testing.assert_close(restored.encoder.field(actual_state), actual_fields[:, -1], rtol=0, atol=0)

    def test_stateful_student_frozen_encoder_and_field_only_partial_macro(self):
        for memory, seed in (('multi', 43), ('none', 47)):
            with self.subTest(memory=memory):
                teacher, history, coords, graph = fixture(memory=memory, seed=seed)
                student = StatefulStudent(teacher, coords, graph, freeze_encoder=True)
                self.assertTrue(student.training)
                self.assertFalse(student.encoder.training)
                student.eval()
                self.assertFalse(student.training)
                self.assertFalse(student.encoder.training)
                student.train()
                self.assertTrue(student.training)
                self.assertFalse(student.encoder.training)
                self.assertTrue(all(not parameter.requires_grad for parameter in student.encoder.parameters()))
                with torch.no_grad():
                    student.field_head[-1].weight.zero_()
                    student.field_head[-1].bias.fill_(.05)
                # Only this observed prefix enters the single encoder call; the fixture suffix is withheld.
                past = history[:, :3].clone()
                before = past.clone()
                with patch.object(student.encoder, 'initial_state', wraps=student.encoder.initial_state) as encode:
                    cropped = student.rollout(past, coords, graph, 7, checkpoint_steps=True)
                self.assertEqual(encode.call_count, 1)
                self.assertIs(encode.call_args.args[0], past)
                self.assertEqual(tuple(encode.call_args.args[0].shape), (1, 3, 4, 2))
                torch.testing.assert_close(past, before, rtol=0, atol=0)
                self.assertIsInstance(cropped, torch.Tensor)
                self.assertEqual(tuple(cropped.shape), (1, 7, 4, 2))
                cropped.square().mean().backward()
                self.assertTrue(all(parameter.grad is None for parameter in student.encoder.parameters()))
                self.assertGreater(float(student.field_head[-1].weight.grad.abs().sum()), 0.)
                with torch.no_grad():
                    boundary, dense = student.rollout_state(student.initial_state(past), 2)
                torch.testing.assert_close(cropped, dense[:, :7], rtol=0, atol=0)
                torch.testing.assert_close(student.encoder.field(boundary), dense[:, -1], rtol=0, atol=0)
                # Seven fields stop at14ms, whereas this complete macro state belongs to20ms.
                self.assertGreater(float((student.encoder.field(boundary) - cropped[:, -1]).abs().max()), 0.)

    def test_memory_closure_keeps_autonomous_rollout_and_anchor_gradient(self):
        from models.common.long_horizon import memory_closure_loss, rollout_with_anchor
        model, history, coords, graph = fixture()
        model.train()
        expected = model.rollout(history, coords, graph, 4, checkpoint_steps=True)
        actual, anchor = rollout_with_anchor(model, history, coords, graph, 4, 2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(anchor.requires_grad)
        loss, _ = memory_closure_loss(model, anchor, history, actual.detach(), 2)
        loss.backward()
        self.assertGreater(float(model.hidden_head[-1].weight.grad.abs().sum()), 0.)

    def test_self_reencoding_prefix_does_not_depend_on_requested_end(self):
        from models.common.long_horizon import rollout_reencoded
        model, history, coords, graph = fixture()
        model.eval()
        full = rollout_reencoded(model, history, coords, graph, 6, 2)
        prefix = rollout_reencoded(model, history, coords, graph, 4, 2)
        original = model.rollout(history, coords, graph, 2)
        torch.testing.assert_close(full[:, :4], prefix, rtol=0, atol=0)
        torch.testing.assert_close(full[:, :2], original, rtol=0, atol=0)

    def test_late_nrmse_averages_channels_after_space_time_rmse(self):
        from models.common.long_horizon import late_nrmse_loss
        prediction = torch.zeros(1, 750, 4, 2, requires_grad=True)
        target = torch.zeros_like(prediction)
        with torch.no_grad():
            prediction[:, 250:, :, 0] = .06
            prediction[:, 250:, :, 1] = .12
        loss = late_nrmse_loss(prediction, target)
        torch.testing.assert_close(loss, torch.tensor(.09), rtol=1e-6, atol=1e-7)
        loss.backward()
        self.assertEqual(float(prediction.grad[:, :250].abs().sum()), 0.)
        self.assertGreater(float(prediction.grad[:, 250:].abs().sum()), 0.)

    def test_target_window_selects_case_mean_nrmse_from_matching_summary(self):
        from models.Pure_ODE.finetune_horizon import target_score
        candidate = {"summary": {"500-2000": {"v_nrmse": .045, "ca_nrmse": .05},
                                 "1000-2000": {"v_nrmse": .09, "ca_nrmse": .08}}}
        reference = {"summary": {"500-2000": {"v_nrmse": .06, "ca_nrmse": .055},
                                 "1000-2000": {"v_nrmse": .07, "ca_nrmse": .065}}}
        self.assertEqual(target_score(candidate), .09)
        self.assertEqual(target_score(candidate, "500-2000"), .05)
        self.assertLess(target_score(candidate, "500-2000"), target_score(reference, "500-2000"))
        self.assertGreater(target_score(candidate), target_score(reference))

    def test_trajectory_consistency_requires_both_global_and_pointwise_limits(self):
        from models.common.long_horizon import trajectory_consistency
        reference = torch.zeros(100000)
        actual = reference.clone()
        actual[0] = 2.1e-5
        self.assertTrue(trajectory_consistency(actual, reference)['passed'])
        actual.fill_(2.1e-5)
        broad = trajectory_consistency(actual, reference)
        self.assertLess(broad['max_abs_normalized'], 1e-3)
        self.assertFalse(broad['passed'])
        actual.zero_()
        actual[0] = .002
        isolated = trajectory_consistency(actual, reference)
        self.assertLess(isolated['rmse_normalized'], 1e-5)
        self.assertFalse(isolated['passed'])

    def test_fractional_queries_keep_the_internal_grid_and_checkpoint_gradients(self):
        model, history, coords, graph = fixture(memory='none')

        def nonlinear_rhs(state, coords, adjacency):
            field = .2 * state[..., :2] + .03 * state[..., 2:4].square()
            return torch.cat((field, .2 * state[..., 2:]), dim=-1)

        with patch.object(model, 'rhs', side_effect=nonlinear_rhs):
            model.eval()
            with torch.no_grad():
                regular = model.forecast(history, coords, graph, [1., 2., 3., 4.])
                mixed = model.forecast(history, coords, graph, [.5, 1., 2.25, 4.])
                independent = model.forecast(history, coords, graph, [2.25])
            torch.testing.assert_close(mixed[:, 1], regular[:, 0], rtol=0, atol=0)
            torch.testing.assert_close(mixed[:, 2], independent[:, 0], rtol=0, atol=0)
            torch.testing.assert_close(mixed[:, 3], regular[:, 3], rtol=0, atol=0)
            model.train()
            direct = model.forecast(history, coords, graph, [.5, 1., 2.25, 4.])
            direct.square().mean().backward()
            gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                         if parameter.grad is not None}
            self.assertGreater(sum(float(value.abs().sum()) for value in gradients.values()), 0.)
            model.zero_grad(set_to_none=True)
            checkpointed = model.forecast(history, coords, graph, [.5, 1., 2.25, 4.], checkpoint_steps=True)
            checkpointed.square().mean().backward()
            torch.testing.assert_close(checkpointed, direct, rtol=0, atol=0)
            for name, parameter in model.named_parameters():
                if name in gradients:
                    torch.testing.assert_close(parameter.grad, gradients[name])

    def test_constant_derivatives_integrate_in_ms_without_future_gru(self):
        model, history, coords, graph = fixture(memory='none')
        model.eval()
        rate = torch.tensor([.01, -.02])
        with torch.no_grad():
            model.field_head[-1].weight.zero_()
            model.field_head[-1].bias.copy_(torch.atanh(rate / model.field_rate_scale))
            model.hidden_head[-1].weight.zero_()
            model.hidden_head[-1].bias.fill_(float(torch.atanh(torch.tensor(.1 / model.hidden_rate_scale))))
            initial = model.initial_state(history)
            with patch.object(model.history_cell, 'forward', side_effect=AssertionError('GRU used in future')):
                final = model.advance(initial, coords, graph, 4.)
            torch.testing.assert_close(model.field(final), history[:, -1] + 4 * rate)
            torch.testing.assert_close(final[..., 2:], initial[..., 2:] + .4)
            outputs = model.forecast(history, coords, graph, [1., 2.5, 4.])
            expected = history[:, -1:] + torch.tensor([1., 2.5, 4.])[None, :, None, None] * rate
            torch.testing.assert_close(outputs, expected)

    def test_zero_readout_matches_same_seed_no_region_model(self):
        regional, history, coords, graph = fixture()
        baseline, _, _, _ = fixture(memory='none')
        with torch.no_grad():
            actual = regional.eval().forecast(history, coords, graph, [2., 4.])
            expected = baseline.eval().forecast(history, coords, graph, [2., 4.])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(any('drive_net' in name or 'feedback_weight' in name for name, _ in baseline.named_parameters()))

    def test_regional_history_uses_frames_before_gradient_tail(self):
        model, history, _, _ = fixture()
        model.train()
        changed = history.clone()
        changed[:, 0] += .4
        first, second = model.initial_state(history), model.initial_state(changed)
        torch.testing.assert_close(model.field(first), model.field(second), rtol=0, atol=0)
        self.assertGreater((model.global_state(first) - model.global_state(second)).abs().max().item(), 0.)

    def test_regional_state_changes_both_direct_derivatives(self):
        model, history, coords, graph = fixture()
        model.context_to_local.weight.data.normal_(std=.1)
        state = model.initial_state(history)
        changed = state.clone()
        changed[:, model.node_count:, :model.memory_dim] += .5
        first, second = model._rhs(state, coords, graph), model._rhs(changed, coords, graph)
        self.assertGreater((model.field(first) - model.field(second)).abs().max().item(), 0.)
        self.assertGreater((first[:, :4, 2:] - second[:, :4, 2:]).abs().max().item(), 0.)

    def test_checkpointed_gradients_match_and_reach_memory(self):
        model, history, coords, graph = fixture(constraint='hard')
        model.context_to_local.weight.data.normal_(std=.1)
        predicted = model.forecast(history, coords, graph, [2., 4.])
        predicted.square().mean().backward()
        gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
        for name in ('field_head.3.weight', 'hidden_head.3.weight', 'drive_net.0.weight', 'feedback_weight'):
            self.assertGreater(gradients[name].abs().sum().item(), 0., name)
        model.zero_grad(set_to_none=True)
        recomputed = model.forecast(history, coords, graph, [2., 4.], checkpoint_steps=True)
        recomputed.square().mean().backward()
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            torch.testing.assert_close(parameter.grad, gradients[name])

    def test_restore_preserves_geometry_and_forecast(self):
        model, history, coords, graph = fixture(constraint='hard')
        payload = {'model_config': model.config(), 'model_state_dict': model.state_dict()}
        stream = io.BytesIO()
        torch.save(payload, stream)
        stream.seek(0)
        restored, _ = trainer.restore_model(torch.load(stream, weights_only=False), 'cpu')
        with torch.no_grad():
            torch.testing.assert_close(model.eval().forecast(history, coords, graph, [2., 4.]),
                                       restored.eval().forecast(history, coords, graph, [2., 4.]), rtol=0, atol=0)

    def test_hard_memory_conditional_contraction(self):
        model, _, _, _ = fixture(constraint='hard')
        model.double()
        model.feedback_weight.data.mul_(30)
        self.assertTrue((torch.linalg.matrix_norm(model.feedback_matrix(), ord=2) <= 1 + 1e-12).all())
        first = torch.randn(1, model.region_count, 6, dtype=torch.float64)
        second, drive = torch.randn_like(first), torch.randn_like(first)
        difference = first - second
        derivative = model.memory_rhs(first, drive) - model.memory_rhs(second, drive)
        bound = -.5 * model.rates()[0].min() * difference.square().sum()
        self.assertLessEqual((difference * derivative).sum().item(), bound.item() + 1e-10)

    def test_window_queries_preserve_absolute_time_order_and_duplicates(self):
        from models.Pure_ODE.forecast_window import predict_at_times, requested_times
        model, history, coords, graph = fixture()
        model.eval()
        times = requested_times(1000., 2000., 2., [506., 500., 502.5, 506.])
        actual = predict_at_times(model, history, coords, graph, times)
        with torch.no_grad():
            expected = model.forecast(history, coords, graph, [0., 2.5, 6.])
        torch.testing.assert_close(actual, expected[:, [2, 0, 1, 2]], rtol=0, atol=0)
        np.testing.assert_array_equal(requested_times(1000.25, 1002., .75),
                                      [1000.25, 1001., 1001.75, 1002.])

    def test_window_entry_reads_only_observed_frames_by_default(self):
        from models.Pure_ODE.forecast_window import observed_history
        calls = []
        class Batch:
            def fields(self, sample, start, stop):
                calls.append((sample, start, stop))
                values = np.zeros((stop - start, 4, 2), dtype=np.float32)
                values[..., 0], values[..., 1] = -80., .0001
                return values
        actual = observed_history(Batch(), 3, Scaler(), 'cpu')
        self.assertEqual(calls, [(3, 0, 251)])
        self.assertEqual(tuple(actual.shape), (1, 251, 4, 2))

    def test_optional_truth_export_interpolates_saved_frames(self):
        from models.Pure_ODE.forecast_window import truth_at_times
        class Batch:
            def fields(self, sample, start, stop):
                times = np.arange(start, stop, dtype=np.float32) * 2
                values = np.empty((len(times), 4, 2), dtype=np.float32)
                values[..., 0] = times[:, None] * 3 - 80
                values[..., 1] = times[:, None] * .00001
                return values
        actual = truth_at_times(Batch(), 0, [7.5, 1., 4.])
        np.testing.assert_allclose(actual[:, 0, 0], [-57.5, -77., -68.], rtol=0, atol=1e-6)
        np.testing.assert_allclose(actual[:, 0, 1], [.000075, .00001, .00004], rtol=1e-6, atol=0)

    def test_future_labels_never_enter_forecast(self):
        model, _, coords, graph = fixture()
        model.context_to_local.weight.data.normal_(std=.1)

        class Batch:
            future = 0.

            def fields(self, sample, start, stop):
                values = np.zeros((stop - start, 4, 2), dtype=np.float32)
                values[..., 0], values[..., 1] = -80., .0001
                if start > OBSERVED_END:
                    values[:] = self.future
                return values

        batch = Batch()
        data = {'coords': coords, 'adjacency': graph}
        with torch.no_grad():
            first = evaluation.forecast_case(model.eval(), batch, 0, data, Scaler(), 'cpu', 250, 252)[2]
            batch.future = np.nan
            second = evaluation.forecast_case(model, batch, 0, data, Scaler(), 'cpu', 250, 252)[2]
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_ar_and_old_ode_initialization_are_rejected(self):
        for flag in ('--ar-checkpoint', '--init-checkpoint'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(['--model', 'pure', '--data-dir', '.', flag, 'old.pt'])

    def test_scratch_training_and_same_model_resume(self):
        _, history, coords, graph = fixture()
        target = history[:, -1:].repeat(1, 2, 1, 1) + .01
        data = {'nodes': 4, 'coords': coords, 'coords_physical': coords.numpy(), 'adjacency': graph}
        with tempfile.TemporaryDirectory() as directory:
            args = parse_args(['--model', 'pure', '--data-dir', '.', '--output-dir', directory, '--device', 'cpu',
                                    '--global-memory', 'multi', '--memory-constraint', 'hard', '--memory-dim', '6',
                                    '--region-bins', '2', '--width', '8', '--graph-layers', '1', '--epochs', '1',
                                    '--steps-per-epoch', '1', '--unroll-steps', '2', '--mixed-unroll-steps', '2',
                                    '--warmup-epochs', '1', '--val-cases', '0', '--history-noise', '0', '--loss-nodes', '4'])
            batch = (history.numpy(), target.numpy(), 4)
            with patch.object(trainer, 'training_batch', return_value=batch):
                trainer.train(args, data, 'cpu')
                initial = torch.load(Path(directory) / 'initial.pt', weights_only=False)
                last = torch.load(Path(directory) / 'last.pt', weights_only=False)
                self.assertFalse(initial['initialization']['pretrained_weights'])
                self.assertFalse(initial['initialization']['ar_step_operator'])
                self.assertFalse(torch.equal(initial['model_state_dict']['field_head.3.weight'],
                                             last['model_state_dict']['field_head.3.weight']))
                args.resume, args.epochs = Path(directory) / 'last.pt', 2
                trainer.train(args, data, 'cpu')
            log = json.loads((Path(directory) / 'training_log.json').read_text())
            self.assertEqual(log[-1]['total_updates'], 2)
            self.assertEqual(len(log), 2)


class StableLatentFlowTests(unittest.TestCase):
    def flow_fixture(self):
        from models.surrogates.distillation.trajectory_student import StableLatentFlow
        _, history, _, _ = fixture(memory='none', seed=83)
        basis, _ = torch.linalg.qr(torch.randn(8, 3, dtype=torch.float64), mode='reduced')
        scaler = Scaler()
        references = torch.from_numpy(scaler.decode(history.numpy()[0, [0, 2, 4]])).double()
        model = StableLatentFlow(basis, references, scaler.state_dict(), pairs=4).eval()
        observed = references[1:2] + references.new_tensor([3.25, .000021])
        return model, observed

    def residual_fixture(self):
        from models.surrogates.distillation.train_latent_flow import (HistorySelector, LatentFlowPredictor,
                                               fit_initializer_pca, initializer_feature_scale,
                                               fixed_spectrum_design)
        from models.surrogates.distillation.trajectory_student import ResidualHiddenInitializer
        flow, _ = self.flow_fixture()
        flow = flow.float()
        encoder, history, _, _ = fixture(memory='multi', seed=97)
        encoder.eval()
        histories = torch.cat((history, history + .013 * torch.randn_like(history),
                               history.flip(1) * .9 + .02), 0)
        frames, nodes = torch.tensor([0, 2, 4]), torch.tensor([0, 2])
        raw, encoded = [], []
        with torch.inference_mode():
            for query in histories[:, None]:
                state = encoder.initial_state(query)
                local = state[0, :4, 2:].index_select(0, nodes)
                regional = encoder.global_state(state)[0]
                raw.append(query[0].index_select(0, frames).index_select(1, nodes).flatten())
                encoded.append(torch.cat((local.half().float().flatten(), regional.half().float().flatten())))
        raw, encoded = torch.stack(raw).clone(), torch.stack(encoded).clone()
        encoded_scale = torch.full_like(encoded[0], .8)
        selector_saved = {'base': {'reference_features': raw, 'frame_indices': frames, 'node_indices': nodes},
                          'encoder_saved': {'model_config': encoder.config(), 'model_state_dict': encoder.state_dict()},
                          'policy': {'mix': .5, 'neighbors': 2},
                          'metric': {'encoded_features': encoded / encoded_scale, 'encoded_scale': encoded_scale,
                                     'raw_pair_scale': .3, 'encoded_pair_scale': .7}}
        predictor = LatentFlowPredictor(flow, HistorySelector(selector_saved, 'cpu')).eval()
        fresh = [predictor.selector.select_with_features(query, i) for i, query in enumerate(histories[:, None])]
        raw, encoded = torch.stack([v[2] for v in fresh]).clone(), torch.stack([v[3] for v in fresh]).clone()
        scale = initializer_feature_scale(predictor.selector, raw.shape[-1], encoded.shape[-1], raw)
        mean, projection, eigenvalues = fit_initializer_pca(torch.cat((raw, encoded), -1), scale, rank=2)
        self.assertTrue((eigenvalues > 0).all())
        _, design = fixed_spectrum_design(flow, 7)
        fixed = torch.tensor([150., .0012], dtype=torch.float64)
        basis = flow.spatial_basis.double() * (flow.metric_ranges.double() / fixed).repeat(4)[:, None]
        metric = basis.T @ basis
        left = torch.linalg.cholesky(metric)
        weighted = torch.einsum('ab,tbd->tad', left.T, design.reshape(7, flow.rank, 8)).reshape(-1, 8)
        hessian = weighted.T @ weighted + 1e-3 * weighted.square().sum() / 8 * torch.eye(8, dtype=torch.float64)
        head = ResidualHiddenInitializer(mean.float(), scale, projection.float(),
                                         torch.linalg.cholesky(hessian), width=8)
        return predictor, head, selector_saved, histories, raw, encoded, hessian

    def test_residual_initializer_single_features_zero_head_metric_and_fresh_targets(self):
        from models.surrogates.distillation.train_latent_flow import (LatentFlowPredictor, fixed_spectrum_design,
                                               fresh_runtime_targets, initializer_coordinate_loss)
        parent, head, _, histories, raw, encoded, hessian = self.residual_fixture()
        selector = parent.selector
        original_encoder = selector.encoder_graph
        calls = {'count': 0}

        def counted(query):
            calls['count'] += 1
            return original_encoder(query)

        selector.encoder_graph = counted
        ids, weights, query, latent = selector.select_with_features(histories[:1])
        self.assertEqual(calls['count'], 1)
        distance = ((selector.base.reference_features - query[None]).double().square().mean(-1)
                    * .5 / selector.raw_pair_scale
                    + (selector.encoded_features - latent[None]).double().square().mean(-1)
                    * .5 / selector.encoded_pair_scale)
        expected_ids = distance.argsort(stable=True)[:2]
        expected_weights = (-distance[expected_ids] / (distance[expected_ids[-1]] + 1e-12)).exp()
        self.assertTrue(torch.equal(ids, expected_ids))
        self.assertTrue(torch.equal(weights, (expected_weights / expected_weights.sum()).float()))
        calls['count'] = 0
        old_ids, old_weights = selector.select(histories[:1])
        self.assertEqual(calls['count'], 1)
        self.assertTrue(torch.equal(ids, old_ids) and torch.equal(weights, old_weights))
        excluded, _, query_again, latent_again = selector.select_with_features(histories[:1], 0)
        self.assertNotIn(0, excluded.tolist())
        self.assertTrue(torch.equal(query, query_again) and torch.equal(latent, latent_again))
        expected_state = parent.initial_state(histories[:1])
        predictor = LatentFlowPredictor(parent.flow, selector, head).eval()
        calls['count'] = 0
        actual_state = predictor.initial_state(histories[:1])
        self.assertEqual(calls['count'], 1)
        for actual, expected in zip(actual_state, expected_state):
            self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(head.metric_factor.dtype, torch.float64)
        torch.testing.assert_close(predictor.rollout_state(actual_state, 9)[1],
                                   parent.rollout_state(expected_state, 9)[1], rtol=0, atol=0)
        target = torch.randn(3, 8, dtype=torch.float64) * .04
        loss = initializer_coordinate_loss(head, raw, encoded, target)
        explicit = torch.einsum('bi,ij,bj->b', target, hessian, target).mean() / hessian.trace()
        torch.testing.assert_close(loss, explicit, rtol=1e-12, atol=1e-12)
        flow = predictor.flow
        observed = flow.reference_fields.clone()
        cached = flow.initialize_from_weights(torch.arange(3)[:, None], torch.ones(3, 1), observed)
        fresh = flow.initialize_from_weights(torch.tensor([[1, 2], [0, 2], [0, 1]]),
                                              torch.tensor([[.3, .7], [.4, .6], [.2, .8]]),
                                              observed + observed.new_tensor([.01, 1e-8]))
        steps = 7
        fixed = torch.tensor([150., .0012], dtype=torch.float64)
        basis = flow.spatial_basis.double() * (flow.metric_ranges.double() / fixed).repeat(4)[:, None]
        gram = basis.T @ basis
        decay = torch.exp(-flow._offsets(steps, None) / flow.correction_tau_ms).double()[None, :, None, None]
        truth = observed.double()[:, None] + torch.randn(3, steps, 4, 2, dtype=torch.float64) * fixed * .03

        def baseline(state):
            reference, anchor, correction = state[2:]
            difference = anchor - reference
            return anchor.double()[:, None] + decay * correction.double()[:, None] - difference.double()[:, None]

        def direct_target(state):
            rhs = ((truth - baseline(state)) / fixed).flatten(2) @ basis
            return torch.linalg.solve(gram, rhs.flatten(0, 1).T).T.reshape(3, steps, flow.rank)

        translated = fresh_runtime_targets(flow, direct_target(cached), cached, fresh)
        torch.testing.assert_close(translated, direct_target(fresh), rtol=1e-11, atol=1e-11)
        _, design = fixed_spectrum_design(flow, steps)
        factor = torch.linalg.cholesky(gram)
        weighted = torch.einsum('ab,tbd->tad', factor.T, design.reshape(steps, flow.rank, 8)).reshape(-1, 8)
        hessian = weighted.T @ weighted + 1e-3 * torch.eye(8, dtype=torch.float64)
        center = fresh[0].flatten(1).double()
        residual = translated - (center @ design.T).reshape(3, steps, flow.rank)
        rhs = weighted.T @ (residual @ factor).flatten(1).T
        physical = ((truth - baseline(fresh)) / fixed).flatten(2)
        physical -= (center @ design.T).reshape(3, steps, flow.rank) @ basis.T
        independent_rhs = design.T @ (physical @ basis).flatten(1).T
        torch.testing.assert_close(torch.linalg.solve(hessian, rhs),
                                   torch.linalg.solve(hessian, independent_rhs), rtol=1e-10, atol=1e-10)

    def test_residual_initializer_gradients_standalone_reload_and_native_continuation(self):
        from models.surrogates.distillation.train_latent_flow import LatentFlowPredictor, initializer_coordinate_loss, load_predictor
        parent, head, selector_saved, histories, raw, encoded, _ = self.residual_fixture()
        with torch.no_grad():
            head.network[-1].weight.normal_(std=.001)
            head.network[-1].bias.fill_(.001)
        model = LatentFlowPredictor(parent.flow, parent.selector, head).train()
        loss = initializer_coordinate_loss(head, raw, encoded, torch.full((3, 8), .02, dtype=torch.float64))
        loss = loss + (model(histories[:1], 3) / model.flow.metric_ranges).square().mean()
        loss.backward()
        for name, parameter in head.network.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.norm()), 0., name)
        self.assertTrue(all(value.grad is None for value in model.flow.parameters()))
        self.assertTrue(all(value.grad is None for value in model.selector.parameters()))
        self.assertTrue(all(not value.requires_grad for value in model.flow.parameters()))
        self.assertFalse(head.metric_factor.requires_grad)
        model.eval()
        with torch.no_grad():
            baseline_state = parent.initial_state(histories[:1])
        original_encoder = model.selector.encoder_graph
        calls = {'count': 0}

        def counted(query):
            calls['count'] += 1
            return original_encoder(query)

        model.selector.encoder_graph = counted
        with torch.no_grad():
            initial = model.initial_state(histories[:1])
            self.assertFalse(torch.equal(initial[0], baseline_state[0]))
            for actual, expected in zip(initial[2:], baseline_state[2:]):
                self.assertTrue(torch.equal(actual, expected))
            observed = histories[0, -1] * model.flow.field_scale + model.flow.field_minimum
            self.assertTrue(torch.equal(model.flow.decode_state(initial)[0], observed))
            whole_state, whole = model.rollout_state(initial, 1000)
            boundary, first = model.rollout_state(initial, 750)
            resumed, last = model.rollout_state(boundary, 250)
        self.assertEqual(calls['count'], 1)
        self.assertEqual(whole.dtype, torch.float32)
        self.assertTrue(torch.isfinite(whole).all())
        difference = (whole - torch.cat((first, last), 1)) / model.flow.metric_ranges
        self.assertLessEqual(float(difference.abs().max()), 1e-5)
        for actual, expected in zip(resumed, whole_state):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        payload = model.checkpoint_payload(selector_saved)
        payload.update(parent_checkpoint='missing_parent.pt', trajectory_library='missing_bank')
        stream = io.BytesIO()
        torch.save(payload, stream)
        stream.seek(0)
        with patch.object(torch, 'load', wraps=torch.load) as reader, patch.object(trainer, 'load_checkpoint') as external:
            restored, _, saved = load_predictor(stream, 'cpu')
        self.assertEqual(reader.call_count, 1)
        external.assert_not_called()
        self.assertIn('initializer', saved)
        self.assertEqual(restored.initializer.metric_factor.dtype, torch.float64)
        for name, value in model.initializer.state_dict().items():
            self.assertTrue(torch.equal(value, restored.initializer.state_dict()[name]), name)
        with torch.no_grad():
            replay = restored.initial_state(histories[:1])
            for actual, expected in zip(replay, initial):
                self.assertTrue(torch.equal(actual, expected))
            expected_state, expected = model.rollout_state(boundary, 2)
            actual_state, actual = restored.rollout_state(boundary, 2)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for a, b in zip(actual_state, expected_state):
                self.assertTrue(torch.equal(a, b))
        old_stream = io.BytesIO()
        torch.save(parent.checkpoint_payload(selector_saved), old_stream)
        old_stream.seek(0)
        old, _, _ = load_predictor(old_stream, 'cpu')
        self.assertIsNone(old.initializer)

    def test_case_coefficients_parent_embedding_native_continuation_and_own_reload(self):
        from models.surrogates.distillation.trajectory_student import CaseCoefficientFlow
        from models.surrogates.distillation.train_latent_flow import LatentFlowPredictor, load_predictor
        parent, observed = self.flow_fixture()
        model = CaseCoefficientFlow.from_parent(parent).eval()
        ids, weights = torch.tensor([0, 2]), torch.tensor([.3, .7])
        with torch.no_grad():
            old_state = parent.initialize_from_weights(ids, weights, observed)
            state = model.initialize_from_weights(ids, weights, observed)
            _, old_fields = parent.rollout_state(old_state, 1000)
            _, fields = model.rollout_state(state, 1000)
        torch.testing.assert_close(model.normalized_fields(fields), parent.normalized_fields(old_fields), rtol=1e-11, atol=1e-11)
        self.assertTrue(torch.equal(model.decode_state(state), observed))
        self.assertEqual(len(state), 6)
        self.assertEqual(state[0].dtype, torch.float64)
        self.assertFalse(hasattr(model, 'prototypes'))
        self.assertFalse(hasattr(model, 'readout'))
        self.assertFalse(hasattr(model, 'time_basis'))
        parent = parent.float()
        model = CaseCoefficientFlow.from_parent(parent).eval()
        with torch.no_grad():
            state = model.initialize_from_weights(ids, weights, observed.float())
            parent_state = parent.initialize_from_weights(ids, weights, observed.float())
            whole_state, fields = model.rollout_state(state, 1000)
            _, parent_fields = parent.rollout_state(parent_state, 1000)
            boundary, first = model.rollout_state(state, 750)
            resumed, last = model.rollout_state(boundary, 250)
        self.assertLessEqual(float(((fields - parent_fields) / model.metric_ranges).abs().max()), 1e-5)
        self.assertLessEqual(float(((fields - torch.cat((first, last), 1)) / model.metric_ranges).abs().max()), 1e-5)
        self.assertEqual(fields.dtype, torch.float32)
        self.assertTrue(torch.isfinite(fields).all())
        for actual, expected in zip(resumed, whole_state):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.equal(model.decode_state(state), observed.float()))
        selector_parent, _, selector_saved, histories, _, _, _ = self.residual_fixture()
        predictor = LatentFlowPredictor(CaseCoefficientFlow.from_parent(selector_parent.flow), selector_parent.selector).eval()
        with torch.no_grad():
            initial = predictor.initial_state(histories[:1])
            expected_state, expected_fields = predictor.rollout_state(initial, 7)
        payload = predictor.checkpoint_payload(selector_saved)
        payload.update(parent_checkpoint='missing_parent.pt', trajectory_library='missing_bank')
        stream = io.BytesIO()
        torch.save(payload, stream)
        stream.seek(0)
        with patch.object(torch, 'load', wraps=torch.load) as reader, patch.object(trainer, 'load_checkpoint') as external:
            restored, _, saved = load_predictor(stream, 'cpu')
        self.assertEqual(reader.call_count, 1)
        external.assert_not_called()
        self.assertEqual(saved['model_type'], CaseCoefficientFlow.model_type)
        self.assertIsNone(restored.initializer)
        with torch.no_grad():
            actual_state, actual_fields = restored.rollout_state(restored.initial_state(histories[:1]), 7)
        self.assertTrue(torch.equal(actual_fields, expected_fields))
        for actual, expected in zip(actual_state, expected_state):
            self.assertTrue(torch.equal(actual, expected))

    def test_bounded_case_zero_coefficients_exact_anchor_and_reference_correction(self):
        from models.surrogates.distillation.trajectory_student import (
            BoundedCaseCoefficientFlow, CaseCoefficientFlow)
        template, observed = self.flow_fixture()
        parent = CaseCoefficientFlow.from_parent(template).eval()
        before = {name: value.clone() for name, value in parent.state_dict().items()}
        model = BoundedCaseCoefficientFlow.from_parent(parent).eval()
        self.assertEqual(model.model_type, 'bounded_case_coefficient_flow_v1')
        self.assertEqual(int(torch.count_nonzero(model.coefficients)), 0)
        for name in ('theta', 'raw_decay', 'damping_mask', 'spatial_basis', 'reference_fields'):
            self.assertTrue(torch.equal(getattr(model, name), getattr(parent, name)), name)
            self.assertNotEqual(getattr(model, name).data_ptr(), getattr(parent, name).data_ptr())
        ids, weights = torch.tensor([0, 2]), torch.tensor([.3, .7], dtype=torch.float64)
        state = model.initialize_from_weights(ids, weights, observed)
        self.assertEqual(len(state), 6)
        self.assertEqual(state[3].dtype, torch.float64)
        self.assertEqual(state[5].dtype, torch.float64)
        self.assertTrue(torch.equal(model.decode_state(state), observed))
        with torch.no_grad():
            _, fields = model.rollout_state(state, 7)
            a = model.field_logits(observed)
            expected_logits = state[3] + (a - state[3]) * torch.exp(
                model.theta.new_tensor(-14. / model.correction_tau_ms))
            lower, upper = model.field_bounds.unbind(-1)
            expected = lower + (upper - lower) * expected_logits.sigmoid()
        torch.testing.assert_close(fields[:, -1], expected, rtol=1e-12, atol=1e-14)
        self.assertFalse(torch.equal(fields[:, -1], observed))
        same = model.reference_fields[1:2]
        constant = model.initialize_from_weights(torch.tensor([1]), torch.ones(1), same)
        _, constant_fields = model.rollout_state(constant, 19)
        self.assertTrue(torch.equal(constant_fields, same[:, None].expand_as(constant_fields)))
        native = BoundedCaseCoefficientFlow.from_parent(parent.float())
        initial = native.initialize_from_weights(ids, weights.float(), observed.float())
        self.assertTrue(torch.equal(native.decode_state(initial), observed.float()))
        for name, value in before.items():
            self.assertTrue(torch.equal(model.state_dict()[name], value)
                            if name != 'coefficients' else torch.count_nonzero(model.coefficients) == 0)

    def test_bounded_case_link_zero_gradient_extreme_logits_and_one_step_learning(self):
        from models.surrogates.distillation.trajectory_student import BoundedCaseCoefficientFlow
        template, observed = self.flow_fixture()
        model = BoundedCaseCoefficientFlow.from_parent(template)
        delta = torch.zeros_like(observed, requires_grad=True)
        linked = model.field_link(observed, delta)
        derivative, = torch.autograd.grad(linked.sum(), delta)
        lower, upper = model.field_bounds.unbind(-1)
        p = (observed - lower) / (upper - lower)
        torch.testing.assert_close(derivative, (upper - lower) * p * (1. - p),
                                   rtol=1e-12, atol=1e-14)
        self.assertTrue((derivative > 0).all())
        for sign in (-1., 1.):
            stress = torch.full_like(observed, sign * 1e6, requires_grad=True)
            field = model.field_link(observed, stress)
            gradient, = torch.autograd.grad(field.sum(), stress)
            self.assertTrue(torch.isfinite(field).all())
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertTrue(((field >= lower) & (field <= upper)).all())
        state = model.initialize_from_weights(torch.tensor([1]), torch.ones(1), observed)
        _, fields = model.rollout_state(state, 1)
        target = observed[:, None] + observed.new_tensor([2., .00003])
        loss = ((fields - target) / fields.new_tensor([150., .0012])).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(model.coefficients.grad).all())
        self.assertGreater(float(model.coefficients.grad.abs().sum()), 0.)
        self.assertIsNone(model.theta.grad)
        self.assertIsNone(model.raw_decay.grad)

    def test_bounded_case_native_complete_six_state_continuation(self):
        from models.surrogates.distillation.trajectory_student import BoundedCaseCoefficientFlow
        template, observed = self.flow_fixture()
        model = BoundedCaseCoefficientFlow.from_parent(template.float()).eval()
        self.assertEqual(model._offsets(6, None).dtype, torch.float64)
        with torch.no_grad():
            model.coefficients.normal_(std=.08)
            state = model.initialize_from_weights(torch.tensor([0, 2]), torch.tensor([.4, .6]),
                                                  observed.float())
            six, _ = model.rollout_state(state, 6)
            two, _ = model.rollout_state(state, 2)
            resumed_six, _ = model.rollout_state(two, 4)
            complete, whole = model.rollout_state(state, 1000)
            boundary, first = model.rollout_state(state, 750)
            resumed, tail = model.rollout_state(boundary, 250)
        self.assertLessEqual(float((six[5] - resumed_six[5]).abs().max()), 1e-14)
        self.assertEqual(whole.dtype, torch.float32)
        self.assertTrue(torch.isfinite(whole).all())
        lower, upper = model.field_bounds.unbind(-1)
        self.assertTrue(((whole.double() >= lower) & (whole.double() <= upper)).all())
        difference = (whole - torch.cat((first, tail), 1)) / whole.new_tensor([150., .0012])
        self.assertLessEqual(float(difference.abs().max()), 1e-5)
        self.assertEqual(len(resumed), 6)
        for actual, expected in zip(resumed, complete):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        endpoint = (model.decode_state(complete) - whole[:, -1]) / whole.new_tensor([150., .0012])
        self.assertLessEqual(float(endpoint.abs().max()), 1e-5)

    def test_bounded_case_own_predictor_reload_without_parent_or_library(self):
        from models.surrogates.distillation.trajectory_student import BoundedCaseCoefficientFlow
        from models.surrogates.distillation.train_latent_flow import LatentFlowPredictor, load_predictor
        parent, _, selector_saved, histories, _, _, _ = self.residual_fixture()
        flow = BoundedCaseCoefficientFlow.from_parent(parent.flow)
        with torch.no_grad():
            flow.coefficients.normal_(std=.03)
        model = LatentFlowPredictor(flow, parent.selector).eval()
        with torch.no_grad():
            initial = model.initial_state(histories[:1])
            boundary, first = model.rollout_state(initial, 3)
            expected_state, expected = model.rollout_state(boundary, 4)
        payload = model.checkpoint_payload(selector_saved)
        payload.update(parent_checkpoint='missing_parent.pt', trajectory_library='missing_bank')
        stream = io.BytesIO()
        torch.save(payload, stream)
        stream.seek(0)
        with patch.object(torch, 'load', wraps=torch.load) as reader, patch.object(trainer, 'load_checkpoint') as external:
            restored, scaler, saved = load_predictor(stream, 'cpu')
        self.assertEqual(reader.call_count, 1)
        external.assert_not_called()
        self.assertIsInstance(restored.flow, BoundedCaseCoefficientFlow)
        self.assertEqual(saved['model_type'], BoundedCaseCoefficientFlow.model_type)
        self.assertEqual(restored.flow.config(), flow.config())
        self.assertEqual(scaler.state_dict(), flow.normalization)
        for name, value in flow.state_dict().items():
            self.assertTrue(torch.equal(value, restored.flow.state_dict()[name]), name)
        with torch.no_grad():
            actual_state, actual = restored.rollout_state(boundary, 4)
        self.assertTrue(torch.equal(actual, expected))
        for a, b in zip(actual_state, expected_state):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(restored.flow.decode_state(initial), initial[4]))

    def test_soft_interval_inverse_physical_units_and_exact_anchor(self):
        from models.surrogates.distillation.trajectory_student import (
            CaseCoefficientFlow, SoftIntervalCaseCoefficientFlow)
        template, observed = self.flow_fixture()
        model = SoftIntervalCaseCoefficientFlow.from_parent(
            CaseCoefficientFlow.from_parent(template.float())).eval()
        self.assertEqual(model.link_tau.dtype, torch.float64)
        self.assertTrue(torch.equal(model.link_tau, torch.tensor([150., .0012], dtype=torch.float64) / 50.))
        self.assertEqual(model.field_bounds.dtype, torch.float64)
        self.assertEqual(model._offsets(6, None).dtype, torch.float64)
        interior = torch.tensor([[-30., .004], [-10., .006]], dtype=torch.float64)
        transformed = model.field_transform(interior)
        self.assertLessEqual(float(((transformed - interior) / interior.new_tensor([150., .0012])).abs().max()), 1e-12)
        recovered = model.field_transform(model.field_inverse(observed.float()))
        self.assertLessEqual(float(((recovered - observed.float().double()) / recovered.new_tensor([150., .0012])).abs().max()), 1e-12)
        initial = model.initialize_from_weights(torch.tensor([0, 2]), torch.tensor([.4, .6]), observed.float())
        self.assertTrue(torch.equal(model.decode_state(initial), observed.float()))
        self.assertEqual(len(initial), 6)
        self.assertEqual(initial[3].dtype, torch.float64)
        self.assertEqual(initial[5].dtype, torch.float64)
        same = model.reference_fields[1:2]
        state = model.initialize_from_weights(torch.tensor([1]), torch.ones(1), same)
        latent = model.spatial_basis.new_zeros(1, 1, model.rank)
        latent[..., 0] = .001
        actual = model.decode_latents(state, latent)[:, 0]
        expected_delta = model.spatial_basis[:, 0].reshape(model.node_count, 2).double() * model.metric_ranges.double() * float(latent[..., 0])
        torch.testing.assert_close((actual.double() - same.double()) / model.metric_ranges.double(),
                                   expected_delta[None] / model.metric_ranges.double(), rtol=1e-5, atol=1e-7)

    def test_soft_interval_midpoint_zero_delta_and_extreme_native_bounds(self):
        from models.surrogates.distillation.trajectory_student import (
            CaseCoefficientFlow, SoftIntervalCaseCoefficientFlow)
        template, _ = self.flow_fixture()
        model = SoftIntervalCaseCoefficientFlow.from_parent(CaseCoefficientFlow.from_parent(template.float()))
        lower, upper = model.field_bounds.unbind(-1)
        midpoint = ((lower + upper) / 2.).detach().requires_grad_(True)
        slope, = torch.autograd.grad(model.field_transform(midpoint).sum(), midpoint)
        self.assertTrue(torch.isfinite(slope).all())
        self.assertTrue((slope > 0).all())
        observed = torch.tensor([[[-119.5, .0000001], [-20., .005], [79.5, .0099999], [-1., .0001]]],
                                dtype=torch.float32)
        delta = torch.zeros_like(observed, dtype=torch.float64, requires_grad=True)
        anchored = model.field_link(observed, delta)
        self.assertTrue(torch.equal(anchored, observed))
        derivative, = torch.autograd.grad(anchored.sum(), delta)
        self.assertTrue(torch.isfinite(derivative).all())
        self.assertTrue((derivative > 0).all())
        for sign in (-1., 1.):
            stress = (torch.ones_like(observed, dtype=torch.float64) * model.metric_ranges.double() * (sign * 1e6)).requires_grad_(True)
            field = model.field_link(observed, stress)
            gradient, = torch.autograd.grad(field.sum(), stress)
            self.assertEqual(field.dtype, torch.float32)
            self.assertTrue(torch.isfinite(field).all())
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertTrue(((field.double() >= lower) & (field.double() <= upper)).all())
            if sign < 0:
                self.assertTrue(torch.equal(field[..., 1], torch.zeros_like(field[..., 1])))

    def test_soft_interval_complete_six_state_continuation_and_own_reload(self):
        from models.surrogates.distillation.trajectory_student import (
            CaseCoefficientFlow, SoftIntervalCaseCoefficientFlow)
        from models.surrogates.distillation.train_latent_flow import LatentFlowPredictor, load_predictor
        parent, _, selector_saved, histories, _, _, _ = self.residual_fixture()
        flow = SoftIntervalCaseCoefficientFlow.from_parent(CaseCoefficientFlow.from_parent(parent.flow))
        model = LatentFlowPredictor(flow, parent.selector).eval()
        with torch.no_grad():
            initial = model.initial_state(histories[:1])
            six, _ = model.rollout_state(initial, 6)
            two, _ = model.rollout_state(initial, 2)
            split_six, _ = model.rollout_state(two, 4)
            whole, fields = model.rollout_state(initial, 1000)
            boundary, first = model.rollout_state(initial, 750)
            resumed, last = model.rollout_state(boundary, 250)
        self.assertLessEqual(float((six[5] - split_six[5]).abs().max()), 1e-12)
        difference = (fields - torch.cat((first, last), 1)) / fields.new_tensor([150., .0012])
        self.assertLessEqual(float(difference.abs().max()), 1e-5)
        self.assertEqual(len(resumed), 6)
        for actual, expected in zip(resumed, whole):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        lower, upper = flow.field_bounds.unbind(-1)
        self.assertTrue(torch.isfinite(fields).all())
        self.assertTrue(((fields.double() >= lower) & (fields.double() <= upper)).all())
        stream = io.BytesIO()
        payload = model.checkpoint_payload(selector_saved)
        payload.update(state=boundary, parent_checkpoint='missing_parent.pt', trajectory_library='missing_bank')
        torch.save(payload, stream)
        stream.seek(0)
        with patch.object(torch, 'load', wraps=torch.load) as reader, patch.object(trainer, 'load_checkpoint') as external:
            restored, _, saved = load_predictor(stream, 'cpu')
        self.assertEqual(reader.call_count, 1)
        external.assert_not_called()
        self.assertIs(type(restored.flow), SoftIntervalCaseCoefficientFlow)
        self.assertEqual(restored.flow.config(), flow.config())
        self.assertEqual(restored.flow.link_tau.dtype, torch.float64)
        with torch.no_grad():
            actual_state, actual_fields = restored.rollout_state(saved['state'], 250)
        self.assertTrue(torch.equal(actual_fields, last))
        for actual, expected in zip(actual_state, resumed):
            self.assertTrue(torch.equal(actual, expected))

    def test_soft_interval_inherits_physical_C_without_alias_and_learns(self):
        from models.surrogates.distillation.trajectory_student import (
            CaseCoefficientFlow, SoftIntervalCaseCoefficientFlow)
        template, observed = self.flow_fixture()
        parent = CaseCoefficientFlow.from_parent(template.float())
        with torch.no_grad():
            parent.coefficients.mul_(.01)
        before = {name: value.clone() for name, value in parent.state_dict().items()}
        model = SoftIntervalCaseCoefficientFlow.from_parent(parent)
        self.assertEqual(model.model_type, 'soft_interval_case_coefficient_flow_v1')
        for name, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[name]), name)
        for name, parameter in parent.named_parameters():
            copied = dict(model.named_parameters())[name]
            self.assertNotEqual(parameter.data_ptr(), copied.data_ptr(), name)
            self.assertEqual(parameter.requires_grad, copied.requires_grad, name)
        state = model.initialize_from_weights(torch.tensor([0, 2]), torch.tensor([.4, .6]), observed.float())
        _, fields = model.rollout_state(state, 3)
        target = observed.float()[:, None] + fields.new_tensor([2., .00002])
        ((fields - target) / fields.new_tensor([150., .0012])).square().mean().backward()
        self.assertTrue(torch.isfinite(model.coefficients.grad).all())
        self.assertGreater(float(model.coefficients.grad.abs().sum()), 0.)
        self.assertIsNone(parent.coefficients.grad)
        self.assertIsNone(model.theta.grad)
        self.assertIsNone(model.raw_decay.grad)
        for name, value in before.items():
            self.assertTrue(torch.equal(value, parent.state_dict()[name]), name)

    def test_case_coefficient_physical_ridge_matches_kronecker_and_native_forward(self):
        from models.surrogates.distillation.trajectory_student import StableLatentFlow, CaseCoefficientFlow
        from models.surrogates.distillation.train_latent_flow import case_coefficient_ridge_step, coefficient_clock_design
        template, _ = self.flow_fixture()
        transform = torch.tensor([[1.2, .25, 0.], [0., .7, .2], [.1, 0., 1.5]], dtype=torch.float64)
        parent = StableLatentFlow(template.spatial_basis @ transform, template.reference_fields,
                                 template.normalization, pairs=2, persistent_pairs=1)
        with torch.no_grad():
            parent.theta.copy_(torch.tensor([.31, 1.07], dtype=torch.float64))
            parent.raw_decay.copy_(torch.tensor([-2.2, -1.1], dtype=torch.float64))
        parent_before = {name: value.clone() for name, value in parent.state_dict().items()}
        model = CaseCoefficientFlow.from_parent(parent)
        mixing = torch.tensor([[0., .35, .65], [.7, 0., .3], [.2, .8, 0.]], dtype=torch.float64)
        targets = torch.linspace(-.2, .4, 3 * 9 * 3, dtype=torch.float64).reshape(3, 9, 3)
        conditional = targets.flip(1) + .03 * torch.randn_like(targets)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        input_before = tuple(value.clone() for value in (targets, mixing, conditional))
        fitted, details = case_coefficient_ridge_step(model, targets, mixing, conditional, spatial_chunk=2, case_batch_size=2)
        design = coefficient_clock_design(model, 9)
        fixed = torch.tensor([150., .0012], dtype=torch.float64)
        basis = model.spatial_basis.double() * (model.metric_ranges.double() / fixed).repeat(4)[:, None]
        space_gram = basis.T @ basis
        case_gram, time_gram = mixing.T @ mixing + torch.eye(3, dtype=torch.float64), design.T @ design
        expected_ridge = float(1e-6 * case_gram.trace() / 3 * time_gram.trace() / 4 * space_gram.trace() / 3)
        self.assertEqual(details['ridge'], expected_ridge)
        zero = torch.zeros_like(fitted, requires_grad=True)
        own = torch.einsum('td,ndk->ntk', design, zero)
        mixed = (mixing @ zero.flatten(1)).reshape_as(zero)
        neighbour = torch.einsum('td,ndk->ntk', design, mixed)
        own_error, conditional_error = own - targets, neighbour - conditional
        objective = (own_error @ space_gram * own_error).sum() + (conditional_error @ space_gram * conditional_error).sum() + expected_ridge * zero.square().sum()
        rhs = -.5 * torch.autograd.grad(objective, zero)[0]
        normal = torch.kron(torch.kron(case_gram.contiguous(), time_gram.contiguous()), space_gram.contiguous())
        normal = normal + expected_ridge * torch.eye(fitted.numel(), dtype=torch.float64)
        direct = torch.linalg.solve(normal, rhs.flatten()).reshape_as(fitted)
        torch.testing.assert_close(fitted, direct, rtol=1e-8, atol=1e-9)
        self.assertLessEqual(details['relative_normal_residual'], 1e-10)
        self.assertGreater(details['minimum_denominator'], 0.)
        self.assertLessEqual(details['objective_after'], details['objective_before'] + 1e-10)
        self.assertFalse(details['model_mutated'])
        for name, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[name]), name)
        for actual, expected in zip((targets, mixing, conditional), input_before):
            self.assertTrue(torch.equal(actual, expected))
        for name, value in parent_before.items():
            self.assertTrue(torch.equal(value, parent.state_dict()[name]), name)
        with torch.no_grad():
            model.coefficients.copy_(fitted)
        own_prediction = model.latent_trajectory(torch.arange(3), 9)
        torch.testing.assert_close(own_prediction, torch.einsum('td,ndk->ntk', design, fitted), rtol=1e-11, atol=1e-11)
        ids = torch.tensor([[1, 2], [0, 2], [0, 1]])
        weights = torch.stack([mixing[i, ids[i]] for i in range(3)])
        state = model.initialize_from_weights(ids, weights, model.reference_fields)
        _, conditional_prediction = model.advance_state(state, 9)
        residual = conditional_prediction - conditional
        (own_prediction.square().mean() + (residual @ space_gram * residual).mean()).backward()
        self.assertTrue(torch.isfinite(model.coefficients.grad).all())
        self.assertGreater(float(model.coefficients.grad.norm()), 0.)
        self.assertIsNone(model.theta.grad)
        self.assertIsNone(model.raw_decay.grad)
        model = model.float()
        with torch.no_grad():
            native_state = model.initialize_from_weights(ids, weights.float(), model.reference_fields)
            _, native_fields = model.rollout_state(native_state, 9)
            independent = torch.einsum('td,bdk->btk', coefficient_clock_design(model, 9), native_state[2]).float()
            expected_fields = model.decode_latents(native_state, independent)
        self.assertLessEqual(float(((native_fields - expected_fields) / model.metric_ranges).abs().max()), 1e-5)

    def test_learned_rotations_damping_prototypes_and_readout_have_real_gradients(self):
        model, _ = self.flow_fixture()
        indices = torch.tensor([0, 2])
        latent = model.latent_trajectory(indices, 9)
        state = model.initialize_from_weights(indices[:, None], torch.ones(2, 1),
                                              model.reference_fields.index_select(0, indices))
        _, advanced = model.advance_state(state, 9)
        torch.testing.assert_close(advanced, latent, rtol=0, atol=0)
        target = torch.linspace(-.6, .8, latent.numel(), dtype=torch.float64).reshape_as(latent)
        (latent - target).square().mean().backward()
        for name in ('theta', 'raw_decay', 'prototypes', 'readout'):
            parameter = getattr(model, name)
            self.assertTrue(parameter.requires_grad, name)
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.norm()), 0., name)
        self.assertFalse(hasattr(model, 'time_basis'))
        self.assertFalse(hasattr(model, 'encoder'))

    def test_exact_anchor_contraction_and_complete_state_continue_beyond2000(self):
        model, observed = self.flow_fixture()
        initial = model.initialize_from_weights(torch.tensor([0, 2]), torch.tensor([.3, .7]), observed)
        self.assertTrue(torch.equal(model.decode_state(initial), observed))
        with torch.no_grad():
            complete, fields = model.rollout_state(initial, 1000)
            boundary, first = model.rollout_state(initial, 750)
            resumed, last = model.rollout_state(boundary, 250)
            torch.testing.assert_close(model.normalized_fields(torch.cat((first, last), 1)),
                                       model.normalized_fields(fields), rtol=1e-11, atol=1e-11)
            for actual, expected in zip(resumed, complete):
                torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(model.normalized_fields(model.decode_state(complete)),
                                       model.normalized_fields(fields[:, -1]), rtol=1e-12, atol=1e-12)
            rates = model.damping_rates()
            self.assertEqual(model.persistent_pairs, model.pairs // 4)
            self.assertTrue((rates[:model.persistent_pairs] == 0).all())
            self.assertTrue((rates[model.persistent_pairs:] >= 0).all())
            torch.testing.assert_close(complete[0][:, :model.persistent_pairs].norm(dim=-1),
                                       initial[0][:, :model.persistent_pairs].norm(dim=-1),
                                       rtol=0, atol=1e-12)
            rho = torch.exp(-rates)
            self.assertTrue(((rho > 0) & (rho <= 1)).all())
            self.assertTrue((complete[0].norm(dim=-1) <= initial[0].norm(dim=-1) + 1e-12).all())
            expected_correction = initial[4] * torch.exp(initial[4].new_tensor(-2000. / 100.))
            torch.testing.assert_close(complete[4], expected_correction, rtol=1e-13, atol=0)
            self.assertTrue(torch.isfinite(last).all())
            unchanged, empty = model.advance_state(complete, 0)
            self.assertIs(unchanged, complete)
            self.assertEqual(tuple(empty.shape), (1, 0, model.rank))
            single = model.float()
            initial32 = single.initialize_from_weights(torch.tensor([0, 2]), torch.tensor([.3, .7]), observed.float())
            full32, fields32 = single.rollout_state(initial32, 1000)
            boundary32, first32 = single.rollout_state(initial32, 750)
            resumed32, last32 = single.rollout_state(boundary32, 250)
            joined32 = torch.cat((first32, last32), 1)
            maximum = (single.normalized_fields(joined32) - single.normalized_fields(fields32)).abs().max()
            self.assertLessEqual(float(maximum), 1e-5)
            self.assertEqual(fields32.dtype, torch.float32)
            self.assertTrue(torch.isfinite(fields32).all() and torch.isfinite(joined32).all())
            for actual, expected in zip(resumed32, full32):
                self.assertEqual(actual.dtype, torch.float32)
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            for parameter in single.parameters():
                self.assertEqual(parameter.dtype, torch.float32)

    def test_fixed_spectrum_ridge_blocks_match_forward_and_stationary_objectives(self):
        from models.surrogates.distillation.train_latent_flow import fixed_spectrum_design, fixed_spectrum_ridge_step
        model, _ = self.flow_fixture()
        previous = {name: value.clone() for name, value in model.state_dict().items()}
        steps, width = 9, 2 * model.pairs
        _, design = fixed_spectrum_design(model, steps)
        units = torch.eye(width, dtype=torch.float64).reshape(width, model.pairs, 2)
        future = model._evolve_hidden(units[:, None], model._offsets(steps, None)[None, :, None])
        unit_forward = (future - units[:, None]).flatten(-2) @ model.readout.T
        torch.testing.assert_close(design.reshape(steps, model.rank, width).permute(2, 0, 1),
                                   unit_forward, rtol=1e-12, atol=1e-12)
        target = model.latent_trajectory(torch.arange(3), steps).detach()
        target = target + .1 * torch.randn_like(target)
        fitted_m, fitted_w, report = fixed_spectrum_ridge_step(model, target, case_batch_size=2)
        lambda_m, lambda_w = report['ridge']

        def primal(prototypes, readout):
            evolved = model._evolve_hidden(prototypes[:, None], model._offsets(steps, None)[None, :, None])
            prediction = (evolved - prototypes[:, None]).flatten(-2) @ readout.T
            return (prediction - target).square().sum() + lambda_m * prototypes.square().sum() + lambda_w * readout.square().sum()

        variable_m = fitted_m.detach().requires_grad_(True)
        gradient_m, = torch.autograd.grad(primal(variable_m, model.readout.detach()), variable_m)
        variable_w = fitted_w.detach().requires_grad_(True)
        gradient_w, = torch.autograd.grad(primal(fitted_m, variable_w), variable_w)
        self.assertLess(float(gradient_m.abs().max()), 1e-9)
        self.assertLess(float(gradient_w.abs().max()), 1e-9)
        self.assertLessEqual(report['objective_after_M'], report['objective_before'] + 1e-10)
        self.assertLessEqual(report['objective_after_W'], report['objective_after_M'] + 1e-10)
        for block in ('M_solve', 'W_solve'):
            self.assertEqual(report[block]['cholesky_info'], 0)
            self.assertTrue(report[block]['finite'])
            self.assertLess(report[block]['relative_normal_residual'], 1e-10)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, previous[name]), name)
        expected = primal(fitted_m, fitted_w).detach()
        self.assertAlmostEqual(float(expected), report['objective_after_W'], places=10)
        with torch.no_grad():
            ideal_hidden = model._evolve_hidden(fitted_m[:, None], model._offsets(steps, None)[None, :, None])
            ideal_latent = (ideal_hidden - fitted_m[:, None]).flatten(-2) @ fitted_w.T
        native = model.float()
        with torch.no_grad():
            native.prototypes.copy_(fitted_m)
            native.readout.copy_(fitted_w)
            actual = native.latent_trajectory(torch.arange(3), steps)
            actual_field = (actual @ native.spatial_basis.T).reshape(3, steps, native.node_count, 2) * native.metric_ranges
            ideal_field = (ideal_latent @ native.spatial_basis.double().T).reshape_as(actual_field) * native.metric_ranges.double()
            normalized = (actual_field.double() - ideal_field) / ideal_field.new_tensor([150., .0012])
        self.assertTrue(torch.isfinite(actual).all())
        self.assertLessEqual(float(normalized.abs().max()), 1e-5)

    def test_conditional_ridge_matches_kronecker_forward_and_native_initialization(self):
        from models.surrogates.distillation.train_latent_flow import fixed_spectrum_design, history_conditioned_ridge_step
        model, _ = self.flow_fixture()
        previous = {name: value.clone() for name, value in model.state_dict().items()}
        steps, cases, width = 7, 3, 2 * model.pairs
        mixing = torch.tensor([[0., .8, .2], [.3, 0., .7], [.6, .4, 0.]], dtype=torch.float64)
        raw = model.latent_trajectory(torch.arange(cases), steps).detach() + .04 * torch.randn(cases, steps, model.rank, dtype=torch.float64)
        conditional = raw + .07 * torch.randn_like(raw)
        _, design = fixed_spectrum_design(model, steps)
        fitted_m, fitted_w, report = history_conditioned_ridge_step(model, raw, mixing, conditional, case_batch_size=2)
        lambda_m, lambda_w = report['ridge']
        c = mixing.T @ mixing + torch.eye(cases, dtype=torch.float64)
        g = design.T @ design
        rhs = mixing.T @ (conditional.reshape(cases, -1) @ design) + raw.reshape(cases, -1) @ design
        operator = torch.kron(c.contiguous(), g.T.contiguous()) + lambda_m * torch.eye(cases * width, dtype=torch.float64)
        explicit = torch.linalg.solve(operator, rhs.reshape(-1)).reshape(cases, width)
        torch.testing.assert_close(fitted_m.reshape(cases, width), explicit, rtol=1e-10, atol=1e-10)

        def primal(prototypes, readout):
            offsets = model._offsets(steps, None)[None, :, None]
            mixed = (mixing @ prototypes.reshape(cases, width)).reshape_as(prototypes)
            evolved = model._evolve_hidden(prototypes[:, None], offsets)
            condition_evolved = model._evolve_hidden(mixed[:, None], offsets)
            onehot = (evolved - prototypes[:, None]).flatten(-2) @ readout.T
            conditioned = (condition_evolved - mixed[:, None]).flatten(-2) @ readout.T
            return ((conditioned - conditional).square().sum() + (onehot - raw).square().sum()
                    + lambda_m * prototypes.square().sum() + lambda_w * readout.square().sum())

        variable_m = fitted_m.detach().requires_grad_(True)
        grad_m, = torch.autograd.grad(primal(variable_m, model.readout.detach()), variable_m)
        variable_w = fitted_w.detach().requires_grad_(True)
        grad_w, = torch.autograd.grad(primal(fitted_m, variable_w), variable_w)
        self.assertLess(float(grad_m.abs().max()), 1e-9)
        self.assertLess(float(grad_w.abs().max()), 1e-9)
        self.assertLessEqual(report['objective_after_M'], report['objective_before'] + 1e-10)
        self.assertLessEqual(report['objective_after_W'], report['objective_after_M'] + 1e-10)
        self.assertAlmostEqual(float(primal(fitted_m, fitted_w).detach()), report['objective_after_W'], places=10)
        self.assertTrue(report['M_solve']['denominator_positive'])
        self.assertGreater(report['M_solve']['minimum_denominator'], 0.)
        self.assertEqual(report['W_solve']['cholesky_info'], 0)
        for key in ('M_solve', 'W_solve'):
            self.assertTrue(report[key]['finite'])
            self.assertLess(report[key]['condition_number'], 1e10)
            self.assertLess(report[key]['relative_normal_residual'], 1e-10)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, previous[name]), name)
        ideal = copy.deepcopy(model)
        with torch.no_grad():
            ideal.prototypes.copy_(fitted_m)
            ideal.readout.copy_(fitted_w)
        _, _, second = history_conditioned_ridge_step(ideal, raw, mixing, conditional,
                                                      ridge=report['ridge'], relative_ridge=.5, case_batch_size=2)
        self.assertEqual(second['ridge'], report['ridge'])
        indices = torch.tensor([[1, 2], [0, 2], [0, 1]])
        weights = mixing.gather(1, indices)
        observed = ideal.reference_fields + ideal.reference_fields.new_tensor([2.5, .000017])
        with torch.no_grad():
            ideal_state = ideal.initialize_from_weights(indices, weights, observed)
            _, expected = ideal.rollout_state(ideal_state, steps)
            native = copy.deepcopy(ideal).float()
            native_state = native.initialize_from_weights(indices, weights.float(), observed.float())
            self.assertTrue(torch.equal(native.decode_state(native_state), observed.float()))
            _, actual = native.rollout_state(native_state, steps)
            difference = (actual.double() - expected) / expected.new_tensor([150., .0012])
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(actual.dtype, torch.float32)
        self.assertLessEqual(float(difference.abs().max()), 1e-5)

    def test_own_checkpoint_strict_reload_needs_no_parent_or_trajectory_bank(self):
        from models.surrogates.distillation.trajectory_student import load_latent_flow
        model, observed = self.flow_fixture()
        initial = model.initialize_from_weights(torch.tensor([[1]]), torch.ones(1, 1), observed)
        with torch.no_grad():
            boundary, _ = model.rollout_state(initial, 750)
        payload = model.checkpoint_payload()
        payload.update(parent_checkpoint='missing_parent.pt', trajectory_library='missing_bank')
        stream = io.BytesIO()
        torch.save(payload, stream)
        stream.seek(0)
        with patch.object(torch, 'load', wraps=torch.load) as reader, patch.object(trainer, 'build_model') as parent:
            restored, scaler, saved = load_latent_flow(stream, 'cpu')
        self.assertEqual(reader.call_count, 1)
        parent.assert_not_called()
        self.assertEqual(saved['format_version'], model.model_type)
        self.assertEqual(restored.config(), model.config())
        self.assertEqual(scaler.state_dict(), model.normalization)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, restored.state_dict()[name]), name)
        with torch.no_grad():
            expected_state, expected = model.rollout_state(boundary, 2)
            actual_state, actual = restored.rollout_state(boundary, 2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(actual_state, expected_state):
            self.assertTrue(torch.equal(actual, expected))


if __name__ == '__main__':
    unittest.main()
