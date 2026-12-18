# 测试：积分器、图、AR 族 GraphMemoryODE、数据协议、训练损失和激活事件指标。
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from configs.default_config import OBSERVED_END, OPTION_NAMES, parse_args
from configs import metrics as evaluation
from models.common import trainer
from models.AR.ar_ode import GraphMemoryODE, ReferenceOperator
from configs.data_loader import Scaler, reference_graph
from models.common.graph_ode import rk4_step


def ring(nodes):
    index = torch.arange(nodes)
    adjacency = torch.zeros(nodes, nodes)
    adjacency[index, (index + 1) % nodes] = 0.5
    adjacency[index, (index - 1) % nodes] += 0.5
    return adjacency.to_sparse()


def small_model(seed=43):
    torch.manual_seed(seed)
    model = GraphMemoryODE(dict(width=8, history_steps=4, graph_layers=1))
    with torch.no_grad():
        model.backbone.delta_head[-1].weight.normal_(std=0.02)
    return model


class SolverTests(unittest.TestCase):
    def integrate(self, dt):
        state = torch.ones(1, dtype=torch.float64)
        for _ in range(int(round(2.0 / dt))):
            state = rk4_step(lambda y: -y, state, dt)
        return state.item()

    def test_rk4_converges_on_known_solution(self):
        exact = np.exp(-2.0)
        coarse, fine = self.integrate(0.5), self.integrate(0.25)
        self.assertLess(abs(fine - exact), abs(coarse - exact) / 10)
        self.assertLess(abs(fine - exact), 1.1e-5)


class GraphTests(unittest.TestCase):
    def test_reference_graph_has_seven_row_normalized_neighbours(self):
        grid = np.stack(np.meshgrid(np.arange(10.0), np.arange(10.0)), -1).reshape(-1, 2)
        dense = reference_graph(grid, 7).to_dense()
        self.assertEqual(dense.shape, (100, 100))
        torch.testing.assert_close(dense.sum(1), torch.ones(100))
        self.assertTrue(((dense > 0).sum(1) == 7).all())
        self.assertEqual(float(dense.diagonal().sum()), 0.0)


class GraphMemoryODETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.model = small_model()
        self.history = torch.rand(1, 6, 5, 2)
        self.coords = torch.rand(5, 2)
        self.adjacency = ring(5)

    def test_analytic_continuous_memory_decay(self):
        model = GraphMemoryODE(dict(width=4, graph_layers=0)).double()
        with torch.no_grad():
            for parameter in model.backbone.parameters():
                parameter.zero_()
        state = torch.full((1, 2, 6), 0.5, dtype=torch.float64)
        graph, coords = ring(2).double(), torch.zeros(2, 2, dtype=torch.float64)
        coarse = model.advance(state, coords, graph, 8.0)
        fine = model.advance(state, coords, graph, 8.0, step_ms=0.5)
        exact = 0.5 * np.exp(-2.0)
        torch.testing.assert_close(coarse[..., :2], state[..., :2], rtol=0, atol=0)
        self.assertLess(abs(fine[0, 0, 2].item() - exact), abs(coarse[0, 0, 2].item() - exact) / 10)
        self.assertLess(abs(fine[0, 0, 2].item() - exact), 1e-6)

    def test_anchor_resume_and_irregular_queries(self):
        model = self.model.eval()
        state = model.initial_state(self.history)
        torch.testing.assert_close(state[..., :2], self.history[:, -1], rtol=0, atol=0)
        whole = model.advance(state, self.coords, self.adjacency, 4.0)
        resumed = model.advance(model.advance(state, self.coords, self.adjacency, 1.0), self.coords, self.adjacency, 3.0)
        torch.testing.assert_close(whole, resumed, rtol=0, atol=0)
        queried = model.forecast(self.history, self.coords, self.adjacency, [1.0, 2.5, 4.0])
        self.assertEqual(queried.shape, (1, 3, 5, 2))
        self.assertTrue(torch.isfinite(queried).all())
        self.assertGreater((whole[..., 2:] - state[..., 2:]).abs().max().item(), 0)

    def test_checkpointed_gradients_include_memory_dynamics(self):
        plain = self.model.forecast(self.history, self.coords, self.adjacency, [2.0, 4.0])
        plain.square().mean().backward()
        gradients = {name: p.grad.clone() for name, p in self.model.named_parameters()}
        self.model.zero_grad(set_to_none=True)
        saved = self.model.forecast(self.history, self.coords, self.adjacency, [2.0, 4.0], checkpoint_steps=True)
        saved.square().mean().backward()
        torch.testing.assert_close(plain, saved, rtol=0, atol=0)
        for name, parameter in self.model.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            torch.testing.assert_close(parameter.grad, gradients[name])
        self.assertGreater(gradients["raw_memory_tau"].abs().item(), 0)
        self.assertGreater(gradients["backbone.memory_cell.weight_ih"].abs().sum().item(), 0)

    def test_coordinate_and_node_permutation_equivariance(self):
        permutation = torch.tensor([3, 2, 0, 4, 1])
        graph = self.adjacency.to_dense()[permutation][:, permutation].to_sparse()
        first = self.model.forecast(self.history, self.coords, self.adjacency, [2.0])
        second = self.model.forecast(self.history[:, :, permutation], self.coords[permutation], graph, [2.0])
        torch.testing.assert_close(first[:, :, permutation], second)

    def test_rhs_recomputation_preserves_gradients(self):
        state = self.model.initial_state(self.history).detach().requires_grad_()
        direct = self.model._rhs(state, self.coords, self.adjacency)
        direct.square().sum().backward()
        gradients = {name: p.grad.clone() for name, p in self.model.named_parameters()}
        state_gradient = state.grad.clone()
        self.model.zero_grad(set_to_none=True)
        state.grad = None
        recomputed = self.model.rhs(state, self.coords, self.adjacency)
        recomputed.square().sum().backward()
        torch.testing.assert_close(direct, recomputed, rtol=0, atol=0)
        torch.testing.assert_close(state.grad, state_gradient)
        for name, parameter in self.model.named_parameters():
            torch.testing.assert_close(parameter.grad, gradients[name])

    def test_init_from_ar_copies_every_weight(self):
        reference = ReferenceOperator(width=8, graph_layers=1)
        model = GraphMemoryODE(reference.config())
        model.backbone.load_state_dict(reference.state_dict(), strict=True)
        self.assertEqual(model.config()["reference_config"], reference.config())
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(model.backbone.state_dict()[name], value, rtol=0, atol=0)

    def test_checkpoint_roundtrip(self):
        optimizer = torch.optim.AdamW(self.model.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        payload = trainer.checkpoint_payload(self.model, optimizer, scheduler, Scaler(), 0, 1.0, 500, {"unroll_steps": 8}, {})
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        buffer.seek(0)
        restored, policy = trainer.restore_model(torch.load(buffer, weights_only=False), "cpu")
        self.assertFalse(policy["feedback_clamp"])
        self.assertEqual(payload["training_observation_end_ms"], 500)
        self.assertEqual(payload["supervision_end_ms"], 1000)
        torch.testing.assert_close(self.model.eval().forecast(self.history, self.coords, self.adjacency, [2.0]),
                                   restored.eval().forecast(self.history, self.coords, self.adjacency, [2.0]), rtol=0, atol=0)


class FakeBatch:
    path = Path("train.npz")
    shape = (1, 501, 7)

    def fields(self, sample, start, stop):
        return np.broadcast_to(np.arange(start, stop)[:, None, None], (stop - start, 7, 2)).copy()


class ProtocolTests(unittest.TestCase):
    def test_training_history_cap_with_future_supervision(self):
        batch = FakeBatch()
        data = dict(train=[batch.path], cache=SimpleNamespace(get=lambda path: batch))
        rng = np.random.default_rng(1)
        reached_end = False
        for _ in range(10):
            history, target, anchor = trainer.training_batch(data, Scaler(0, 1000, 0, 1000), rng, 1, 250, 500, observed_end=250)
            self.assertLessEqual(anchor, 250)
            self.assertLessEqual(history.max(), 0.25)
            self.assertLessEqual(target.max(), 0.5)
            self.assertEqual(target.shape[1], 250)
            reached_end |= anchor == 250
        self.assertTrue(reached_end)

    def test_future_values_do_not_change_prediction(self):
        class Batch:
            future = 0.0

            def fields(self, sample, start, stop):
                fields = np.zeros((stop - start, 2, 2), dtype=np.float32)
                fields[..., 0], fields[..., 1] = -80, 0.0001
                if start > OBSERVED_END:
                    fields[:] = self.future
                return fields

        model = GraphMemoryODE(dict(width=8, graph_layers=1)).eval()
        batch = Batch()
        data = dict(coords=torch.zeros(2, 2), adjacency=ring(2))
        with torch.no_grad():
            first = evaluation.forecast_tensors(model, batch, 0, data, Scaler(), "cpu")[2]
            batch.future = float("nan")
            second = evaluation.forecast_tensors(model, batch, 0, data, Scaler(), "cpu")[2]
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertEqual(first.shape, (1, 250, 2, 2))

    def test_validation_cases_follow_the_seed(self):
        batch = SimpleNamespace(shape=(30, 1001, 7))
        data = dict(val=[Path("a.npz"), Path("b.npz")], cache=SimpleNamespace(get=lambda path: batch))
        first = evaluation.split_cases(data, "val", 4, 20260917)
        second = evaluation.split_cases(data, "val", 4, 20260917)
        self.assertEqual(first, second)
        self.assertEqual([path.name for path, _ in first], ["a.npz", "b.npz", "a.npz", "b.npz"])
        self.assertTrue(all(0 <= sample < 30 for _, sample in first))


class LossTests(unittest.TestCase):
    def event_example(self, voltage, mode="split", legacy=False):
        args = parse_args(["--model", "graph_memory_v1", "--data-dir", ".", "--loss-nodes", "0",
                           "--activation-weight", "0", "--event-weight", "1", "--event-loss", mode])
        if legacy:
            del args.event_loss
        scaler = Scaler(v_min=-20, v_max=-15)
        history = torch.tensor([[[[0., .2], [0., .2]]]], dtype=torch.float64)
        target = history.clone()
        target[..., 0] = torch.tensor([np.log(3.), -np.log(3.)], dtype=torch.float64)
        prediction = history.clone()
        prediction[..., 0] = torch.tensor(voltage, dtype=torch.float64)
        prediction.requires_grad_(True)
        adjacency = torch.eye(2, dtype=torch.float64).to_sparse()
        enabled, parts = trainer.field_loss(prediction, history, target, adjacency, scaler, args)
        total_gradient = torch.autograd.grad(enabled, prediction, retain_graph=True)[0]
        args.event_weight = 0
        disabled, _ = trainer.field_loss(prediction, history, target, adjacency, scaler, args)
        event_gradient = torch.autograd.grad(enabled - disabled, prediction)[0]
        return parts["event"], event_gradient, float(enabled), total_gradient

    def test_split_event_keeps_legacy_scalar_and_gradients(self):
        voltage = [np.log(5. / 3.), -np.log(5. / 3.)]
        explicit = self.event_example(voltage)
        legacy = self.event_example(voltage, legacy=True)
        self.assertAlmostEqual(explicit[0], 1. / 48., places=12)
        torch.testing.assert_close(explicit[1][..., 0], torch.tensor([[[-5. / 128., 5. / 128.]]], dtype=torch.float64),
                                   rtol=0, atol=1e-12)
        self.assertEqual(explicit[0], legacy[0])
        self.assertEqual(explicit[2], legacy[2])
        torch.testing.assert_close(explicit[1], legacy[1], rtol=0, atol=0)
        torch.testing.assert_close(explicit[3], legacy[3], rtol=0, atol=0)

    def test_signed_event_has_gradient_on_constant_trace(self):
        split = self.event_example([0., 0.])
        signed = self.event_example([0., 0.], "signed")
        self.assertAlmostEqual(split[0], 1. / 12., places=12)
        self.assertAlmostEqual(signed[0], split[0], places=12)
        torch.testing.assert_close(split[1], torch.zeros_like(split[1]), rtol=0, atol=1e-12)
        torch.testing.assert_close(signed[1][..., 0], torch.tensor([[[-1. / 12., 1. / 12.]]], dtype=torch.float64),
                                   rtol=0, atol=1e-12)
        torch.testing.assert_close(signed[1][..., 1], torch.zeros_like(signed[1][..., 1]), rtol=0, atol=1e-12)

    def test_signed_event_changes_opposite_direction_penalty(self):
        voltage = [-np.log(3.), np.log(3.)]
        split = self.event_example(voltage)
        signed = self.event_example(voltage, "signed")
        self.assertAlmostEqual(split[0], 1. / 6., places=12)
        self.assertAlmostEqual(signed[0], 1. / 3., places=12)
        torch.testing.assert_close(split[1][..., 0], torch.tensor([[[-1. / 16., 1. / 16.]]], dtype=torch.float64),
                                   rtol=0, atol=1e-12)
        torch.testing.assert_close(signed[1][..., 0], torch.tensor([[[-1. / 8., 1. / 8.]]], dtype=torch.float64),
                                   rtol=0, atol=1e-12)

    def test_old_checkpoint_keeps_split_event_loss_over_cli(self):
        cases = [({"training_options": {"history_noise": .001}}, "squared"),
                 ({"training_options": {"activation_loss": "bce"}}, "bce"),
                 ({"training_options": {}}, "bce"), ({}, "bce")]
        for saved, activation in cases:
            with self.subTest(saved=saved):
                args = parse_args(["--model", "pure", "--event-loss", "signed"])
                options = trainer.resolve_settings(args, saved, "training_options", OPTION_NAMES)
                self.assertEqual(options["event_loss"], "split")
                self.assertEqual(args.event_loss, "split")
                self.assertEqual(options["activation_loss"], activation)
        legacy_args = parse_args(["--model", "pure"])
        del legacy_args.event_loss
        options = trainer.resolve_settings(legacy_args, {"training_options": {"history_noise": .001}},
                                           "training_options", OPTION_NAMES)
        self.assertEqual(options["event_loss"], "split")

    def test_event_loss_option_survives_checkpoint_roundtrip(self):
        self.assertEqual(parse_args(["--model", "pure"]).event_loss, "split")
        self.assertIn("event_loss", OPTION_NAMES)
        args = parse_args(["--model", "pure", "--event-loss", "signed"])
        options = trainer.resolve_settings(args, None, "training_options", OPTION_NAMES)
        model = small_model()
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        payload = trainer.checkpoint_payload(model, optimizer, scheduler, Scaler(), 0, 1., 500,
                                             {"unroll_steps": 1}, options)
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=False)
        self.assertEqual(restored["training_options"]["event_loss"], "signed")
        resumed_args = parse_args(["--model", "pure", "--event-loss", "split"])
        resumed = trainer.resolve_settings(resumed_args, restored, "training_options", OPTION_NAMES)
        self.assertEqual(resumed["event_loss"], "signed")
        self.assertEqual(resumed_args.event_loss, "signed")
        self.assertEqual(resumed["activation_loss"], "bce")

    def activation_gradient(self, mode):
        args = parse_args(["--model", "graph_memory_v1", "--data-dir", ".", "--loss-nodes", "0", "--activation-loss", mode, "--activation-weight", "1"])
        prediction = torch.tensor([[[[.1, .2], [.9, .2]], [[.1, .2], [.9, .2]]]], dtype=torch.float64, requires_grad=True)
        target = prediction.detach().flip(2)
        adjacency = torch.eye(2, dtype=torch.float64).to_sparse()
        enabled, _ = trainer.field_loss(prediction, target[:, :1], target, adjacency, Scaler(), args)
        args.activation_weight = 0
        disabled, _ = trainer.field_loss(prediction, target[:, :1], target, adjacency, Scaler(), args)
        return torch.autograd.grad(enabled - disabled, prediction)[0]

    def test_bce_pushes_confident_misses_and_false_activations(self):
        bce, squared = self.activation_gradient("bce"), self.activation_gradient("squared")
        self.assertTrue((bce[:, :, 0, 0] < -0.1).all())
        self.assertTrue((bce[:, :, 1, 0] > 0.1).all())
        self.assertGreater(bce[..., 0].abs().min().item(), 1000 * squared[..., 0].abs().max().item())
        torch.testing.assert_close(bce[..., 1], torch.zeros_like(bce[..., 1]), rtol=0, atol=0)

    def test_loss_parts_are_finite_and_total_matches(self):
        args = parse_args(["--model", "graph_memory_v1", "--data-dir", ".", "--loss-nodes", "0"])
        torch.manual_seed(0)
        prediction = torch.rand(1, 4, 5, 2)
        target, history = torch.rand(1, 4, 5, 2), torch.rand(1, 3, 5, 2)
        total, parts = trainer.field_loss(prediction, history, target, ring(5), Scaler(), args)
        expected = (parts["state"] + args.delta_weight * parts["delta"] + args.spatial_weight * parts["spatial"]
                    + args.activation_weight * parts["activation"] + parts["range"] + args.event_weight * parts["event"])
        self.assertAlmostEqual(float(total), expected, places=5)
        self.assertTrue(all(np.isfinite(value) for value in parts.values()))

    def test_resume_without_stored_activation_loss_keeps_squared(self):
        args = parse_args(["--model", "graph_memory_v1", "--data-dir", "."])
        options = trainer.resolve_settings(args, {"training_options": {"history_noise": 0.001}}, "training_options", OPTION_NAMES)
        self.assertEqual(options["activation_loss"], "squared")
        self.assertEqual(options["history_noise"], 0.001)
        self.assertEqual(args.activation_loss, "squared")
        fresh = trainer.resolve_settings(parse_args(["--model", "graph_memory_v1", "--data-dir", "."]), None, "training_options", OPTION_NAMES)
        self.assertEqual(fresh["activation_loss"], "bce")


class EventTests(unittest.TestCase):
    def test_crossing_metrics_matches_within_tolerance(self):
        truth = np.zeros((10, 2), dtype=bool)
        prediction = np.zeros((10, 2), dtype=bool)
        truth[2, 0], truth[1, 1], truth[6, 1] = True, True, True
        prediction[3, 0], prediction[1, 1] = True, True
        result = evaluation.crossing_metrics(truth, prediction)
        self.assertEqual((result["true_events"], result["predicted_events"], result["matched_events"]), (3, 2, 2))
        self.assertAlmostEqual(result["f1"], 0.8)
        self.assertAlmostEqual(result["matched_time_mae_ms"], 1.0)
        self.assertEqual(result["true_repeated_nodes"], 1)

    def test_trajectory_metrics_on_a_perfect_forecast(self):
        scaler = Scaler()
        threshold = evaluation.threshold_of(scaler)
        target = np.full((250, 3, 2), 0.2, dtype=np.float32)
        target[10:, 0, 0] = 0.9
        initial = target[0].copy()
        result = evaluation.trajectory_metrics(initial, target, target.copy(), scaler)
        self.assertGreater(0.9, threshold)
        self.assertEqual(result["activation"]["matched_events"], 1)
        self.assertEqual(result["activation"]["f1"], 1.0)
        self.assertEqual(result["first_activation"]["time_mae_ms"], 0.0)
        self.assertEqual(result["windows"]["500-1000"]["rmse_mv_nm"], [0.0, 0.0])
        self.assertEqual(len(result["frame_rmse_mv_nm"]), 250)
        self.assertEqual(result["horizon_front_rmse_mv_nm"]["500"], [None, None])


if __name__ == "__main__":
    unittest.main()
