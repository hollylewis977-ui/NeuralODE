# 测试：区域划分 coarse_geometry 和 AR 族的区域记忆模型。
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from configs.default_config import OBSERVED_END
from configs import metrics as evaluation
from models.common import trainer
from models.AR.ar_ode import GraphMemoryODE, SpatialMemoryODE
from configs.data_loader import Scaler
from models.common.graph_ode import coarse_geometry


def fixture(mode='multi', constraint='none'):
    torch.manual_seed(123)
    coords = torch.tensor([[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
    graph = torch.tensor([[0., 1., 0., 0.], [.5, 0., .5, 0.],
                          [0., .5, 0., .5], [0., 0., 1., 0.]]).to_sparse()
    geometry = coarse_geometry(coords.numpy(), graph, bins=2, holes=False)
    model = SpatialMemoryODE(dict(width=8, graph_layers=1, history_steps=3), 4,
                             len(geometry['counts']), mode, 6, constraint)
    model.set_geometry(geometry)
    model.backbone.delta_head[-1].weight.data.normal_(std=.02)
    history = torch.rand(1, 5, 4, 2)
    return model, history, coords, graph


class CoarseGraphTests(unittest.TestCase):
    def test_laplacian_is_symmetric_psd_and_preserves_constants(self):
        model, _, _, _ = fixture()
        laplacian = model.laplacian.double()
        torch.testing.assert_close(laplacian, laplacian.T)
        self.assertGreaterEqual(torch.linalg.eigvalsh(laplacian).min().item(), -1e-10)
        torch.testing.assert_close(laplacian.sum(1), torch.zeros(len(laplacian), dtype=torch.float64))
        torch.testing.assert_close(model.pool(torch.ones(1, 4, 2)), torch.ones(1, 2, 2))

    def test_disconnected_vertices_are_not_merged_even_in_same_cell(self):
        graph = torch.tensor([[0., 1., 0., 0.], [1., 0., 0., 0.],
                              [0., 0., 0., 1.], [0., 0., 1., 0.]]).to_sparse()
        coords = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        geometry = coarse_geometry(coords, graph, bins=1, holes=False)
        self.assertEqual(len(geometry['counts']), 2)
        self.assertEqual(geometry['laplacian'].abs().sum().item(), 0)

    def test_an_edge_crossing_a_hole_cannot_create_a_coarse_shortcut(self):
        coords = np.array([[30., 40.], [50., 40.]])
        graph = torch.tensor([[0., 1.], [1., 0.]]).to_sparse()
        geometry = coarse_geometry(coords, graph, bins=1)
        self.assertEqual(len(geometry['counts']), 2)
        self.assertEqual(geometry['laplacian'].abs().sum().item(), 0)

    def test_valid_hole_boundary_vertices_remain_connected(self):
        coords = np.array([[47.2, 40.], [47.3, 40.2]])
        graph = torch.tensor([[0., 1.], [1., 0.]]).to_sparse()
        geometry = coarse_geometry(coords, graph, bins=1)
        self.assertEqual(len(geometry['counts']), 1)
        self.assertEqual(geometry['counts'].item(), 2)


class GlobalMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_zero_readout_reproduces_copied_baseline_exactly(self):
        model, history, coords, graph = fixture()
        baseline = GraphMemoryODE(model.backbone.config())
        baseline.backbone.load_state_dict(model.backbone.state_dict())
        baseline.raw_memory_tau.data.copy_(model.raw_memory_tau.data)
        model.eval(), baseline.eval()
        with torch.no_grad():
            actual = model.forecast(history, coords, graph, [2., 4.])
            expected = baseline.forecast(history, coords, graph, [2., 4.])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_joint_state_resume_and_nonuniform_queries(self):
        model, history, coords, graph = fixture()
        model.eval()
        model.context_to_local.weight.data.normal_(std=.1)
        state = model.initial_state(history)
        torch.testing.assert_close(model.field(state), history[:, -1], rtol=0, atol=0)
        whole = model.advance(state, coords, graph, 4.)
        resumed = model.advance(model.advance(state, coords, graph, 1.), coords, graph, 3.)
        torch.testing.assert_close(whole, resumed, rtol=0, atol=0)
        self.assertGreater((model.global_state(whole) - model.global_state(state)).abs().max().item(), 0)
        result = model.forecast(history, coords, graph, [1., 2.5, 4.])
        self.assertEqual(result.shape, (1, 3, 4, 2))
        self.assertTrue(torch.isfinite(result).all())

    def test_earlier_observations_change_global_memory_with_same_last_frame(self):
        model, history, _, _ = fixture()
        model.eval()
        changed = history.clone()
        changed[:, :-1, :2, 0] += .3
        first = model.global_state(model.initial_state(history))
        second = model.global_state(model.initial_state(changed))
        self.assertGreater((first - second).abs().max().item(), 1e-5)

    def test_checkpointed_gradients_and_reload(self):
        model, history, coords, graph = fixture(constraint='hard')
        model.context_to_local.weight.data.normal_(std=.1)
        direct = model.forecast(history, coords, graph, [2., 4.])
        direct.square().mean().backward()
        gradients = {name: value.grad.clone() for name, value in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        saved = model.forecast(history, coords, graph, [2., 4.], checkpoint_steps=True)
        saved.square().mean().backward()
        for name, value in model.named_parameters():
            self.assertTrue(torch.isfinite(value.grad).all(), name)
            torch.testing.assert_close(gradients[name], value.grad)
        self.assertGreater(gradients['drive_net.0.weight'].abs().sum().item(), 0)
        self.assertGreater(gradients['feedback_weight'].abs().sum().item(), 0)
        payload = {'model_config': model.config(), 'model_state_dict': model.state_dict(),
                   'normalization': Scaler().state_dict()}
        stream = io.BytesIO()
        torch.save(payload, stream)
        stream.seek(0)
        restored, _ = trainer.restore_model(torch.load(stream, weights_only=False), 'cpu')
        with torch.no_grad():
            torch.testing.assert_close(model.eval().forecast(history, coords, graph, [2.]),
                                       restored.eval().forecast(history, coords, graph, [2.]), rtol=0, atol=0)

    def test_conditional_contraction_of_hard_memory(self):
        model, _, _, _ = fixture(constraint='hard')
        model = model.double()
        model.feedback_weight.data.mul_(30)
        spectral = torch.linalg.matrix_norm(model.feedback_matrix(), ord=2)
        self.assertTrue((spectral <= 1 + 1e-12).all())
        first, second = torch.randn(2, 2, 6, dtype=torch.float64), torch.randn(2, 2, 6, dtype=torch.float64)
        drive = torch.randn_like(first)
        difference = first - second
        derivative = model.memory_rhs(first, drive) - model.memory_rhs(second, drive)
        rate = .5 * model.rates()[0].min()
        self.assertLessEqual((difference * derivative).sum().item(), (-rate * difference.square().sum()).item() + 1e-10)

    def test_zero_feedback_has_finite_constraint_gradients(self):
        for constraint in ('hard', 'soft'):
            model, _, _, _ = fixture(constraint=constraint)
            model.feedback_weight.data.zero_()
            loss = model.feedback_matrix().square().sum() + model.regularization()
            loss.backward()
            self.assertTrue(torch.isfinite(model.feedback_weight.grad).all())
            self.assertEqual(model.feedback_weight.grad.abs().sum().item(), 0.)

    def test_memory_integrator_converges_to_analytic_decay(self):
        model, _, _, _ = fixture()
        model = model.double()
        model.feedback_weight.data.zero_()
        model.laplacian.zero_()
        initial = torch.ones(1, 2, 6, dtype=torch.float64)
        gamma = model.rates()[0].repeat_interleave(model.group_width)
        exact = initial * torch.exp(-gamma * 40)

        def solve(dt):
            state = initial.clone()
            for _ in range(int(40 / dt)):
                f = lambda x: model.memory_rhs(x, torch.zeros_like(x))
                k1 = f(state)
                k2 = f(state + dt * k1 / 2)
                k3 = f(state + dt * k2 / 2)
                k4 = f(state + dt * k3)
                state = state + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
            return (state - exact).abs().max().item()

        self.assertLess(solve(2), solve(4) / 10)

    def test_spatial_control_does_not_use_global_state(self):
        model, history, coords, graph = fixture(mode='spatial')
        model.context_to_local.weight.data.normal_(std=.1)
        state = model.initial_state(history)
        changed = state.clone()
        changed[:, model.node_count:, :model.memory_dim] += 3
        torch.testing.assert_close(model._rhs(state, coords, graph), model._rhs(changed, coords, graph), rtol=0, atol=0)

    def test_global_forecast_is_independent_of_future_labels(self):
        model, _, coords, graph = fixture()
        model.eval()
        model.context_to_local.weight.data.normal_(std=.1)

        class Batch:
            future = 0.

            def fields(self, sample, start, stop):
                value = np.zeros((stop-start, 4, 2), dtype=np.float32)
                value[..., 0], value[..., 1] = -80., .0001
                if start > OBSERVED_END:
                    value[:] = self.future
                return value

        batch = Batch()
        data = {'coords': coords, 'adjacency': graph}
        with torch.no_grad():
            first = evaluation.forecast_case(model, batch, 0, data, Scaler(), 'cpu', 250, 253)[2]
            batch.future = np.nan
            second = evaluation.forecast_case(model, batch, 0, data, Scaler(), 'cpu', 250, 253)[2]
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_node_permutation_preserves_predictions(self):
        model, history, coords, graph = fixture()
        model.eval()
        model.context_to_local.weight.data.normal_(std=.1)
        reordered = trainer.build_model(model.config())
        reordered.load_state_dict(model.state_dict())
        reordered.eval()
        permutation = torch.tensor([2, 0, 3, 1])
        new_graph = graph.to_dense()[permutation][:, permutation].to_sparse()
        reordered.set_geometry(coarse_geometry(coords[permutation].numpy(), new_graph, bins=2, holes=False))
        with torch.no_grad():
            first = model.forecast(history, coords, graph, [2.])
            second = reordered.forecast(history[:, :, permutation], coords[permutation], new_graph, [2.])
        torch.testing.assert_close(first[:, :, permutation], second)

    def test_soft_penalty_backpropagates_and_single_tau_stays_shared(self):
        model, _, _, _ = fixture(mode='single', constraint='soft')
        model.feedback_weight.data.mul_(10)
        penalty = model.regularization()
        penalty.backward()
        self.assertGreater(penalty.item(), 0)
        self.assertGreater(model.feedback_weight.grad.abs().sum().item(), 0)
        model.raw_tau.data.copy_(torch.tensor([-2., 0., 2.]))
        tau = model.rates()[0].reciprocal()
        torch.testing.assert_close(tau, tau[0].expand_as(tau))


if __name__ == '__main__':
    unittest.main()
