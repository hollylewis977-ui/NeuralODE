# 测试：形状指标，以及基础训练的初始化和续训。
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from configs.default_config import parse_args
from configs import metrics as evaluation
from models.common import trainer
from configs.data_loader import Scaler, set_seed
from scripts.evaluate_shape import shape_metrics, summarize


class ShapeMetricTests(unittest.TestCase):
    def setUp(self):
        self.coords = np.stack((np.arange(6), np.zeros(6)), axis=1)
        self.edges = np.array([np.arange(5), np.arange(1, 6)])
        self.truth = np.zeros((50, 6, 2))
        self.truth[:, :3, 0] = 1

    def test_perfect_shape(self):
        result = shape_metrics(self.truth, self.truth.copy(), self.coords, self.edges, .5)
        self.assertEqual(result['activation_dice_mean'], 1.)
        self.assertEqual(result['boundary_mean_distance_reference_units'], 0.)
        self.assertEqual(result['boundary_valid_frames'], 2)

    def test_disappearing_front_is_reported_as_missing(self):
        result = shape_metrics(self.truth, np.zeros_like(self.truth), self.coords, self.edges, .5)
        self.assertEqual(result['activation_dice_mean'], 0.)
        self.assertIsNone(result['boundary_mean_distance_reference_units'])
        self.assertEqual(result['boundary_missing_frames'], 2)
        self.assertEqual(result['boundary_valid_frames'], 0)

    def test_displaced_front_has_positive_distance(self):
        prediction = self.truth.copy()
        prediction[:, 3, 0] = 1
        result = shape_metrics(self.truth, prediction, self.coords, self.edges, .5)
        self.assertLess(result['activation_dice_mean'], 1.)
        self.assertGreater(result['boundary_mean_distance_reference_units'], 0.)

    def test_resting_validation_preserves_undefined_front_error(self):
        observed = torch.zeros(1, 1, 6, 2)
        truth = torch.zeros(1, 250, 6, 2)
        metrics, trajectory = evaluation.case_report(observed, truth, truth, Scaler())
        shape = shape_metrics(truth[0].numpy(), truth[0].numpy(), self.coords, self.edges, .5)
        result = summarize([{**metrics, 'trajectory': trajectory, 'shape': shape}])
        self.assertEqual(result['front_rmse_mv_nm']['500-1000'], [None, None])
        self.assertEqual(result['front_valid_cases']['500-1000'], 0)
        self.assertIsNone(result['boundary_mean_distance_reference_units'])



class InitializationStudyTests(unittest.TestCase):
    def test_study_curriculum_reaches_full_horizon_at_epoch_eight(self):
        args = SimpleNamespace(unroll_steps=250, warmup_epochs=8, mixed_unroll_steps=[8, 16, 64, 128, 250],
                               steps_per_epoch=5)
        actual = [int(trainer.epoch_rollouts(args, epoch, np.random.default_rng(19)).max()) for epoch in range(8)]
        self.assertEqual(actual, [16, 16, 64, 64, 128, 128, 128, 250])

    def test_scratch_controls_share_backbone_and_record_no_pretraining(self):
        graph = torch.tensor([[0., 1., 0., 0.], [.5, 0., .5, 0.],
                              [0., .5, 0., .5], [0., 0., 1., 0.]]).to_sparse()
        data = {'coords_physical': np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.]]),
                'adjacency': graph, 'nodes': 4}
        with tempfile.TemporaryDirectory() as directory:
            saved = []
            for mode in ('none', 'multi'):
                destination = Path(directory)/mode
                args = parse_args(['--model', 'graph_memory', '--mode', 'train', '--data-dir', directory, '--output-dir', str(destination),
                                        '--epochs', '0', '--width', '8', '--graph-layers', '1', '--memory-dim', '6',
                                        '--global-memory', mode, '--seed', '19'])
                set_seed(args.seed)
                with patch('models.common.trainer.restore_model', side_effect=AssertionError('Scratch must not restore weights')):
                    trainer.train(args, data, torch.device('cpu'))
                saved.append(torch.load(destination/'initial.pt', map_location='cpu', weights_only=False))
            for payload in saved:
                self.assertEqual(payload['initialization'], {'kind': 'scratch', 'seed': 19, 'pretrained_weights': False})
                self.assertEqual(payload['epoch'], -1)
                self.assertFalse(payload['optimizer_state_dict']['state'])
            for name, tensor in saved[0]['model_state_dict'].items():
                torch.testing.assert_close(tensor, saved[1]['model_state_dict'][name], rtol=0, atol=0)
            set_seed(19)
            standalone = trainer.build_model(saved[1]['model_config']).state_dict()
            for name, tensor in saved[1]['model_state_dict'].items():
                if name.startswith(('drive_net.', 'context_to_local.')) or name in ('feedback_weight', 'raw_tau', 'raw_diffusion'):
                    torch.testing.assert_close(tensor, standalone[name], rtol=0, atol=0)

    def test_resume_preserves_cumulative_update_count(self):
        with tempfile.TemporaryDirectory() as directory:
            data = {'coords': torch.zeros(4, 2), 'adjacency': torch.eye(4).to_sparse()}
            history = np.full((1, 2, 4, 2), .1, dtype=np.float32)
            target = np.full((1, 1, 4, 2), .2, dtype=np.float32)
            argv = ['--mode', 'train', '--data-dir', directory, '--output-dir', directory, '--width', '8',
                    '--graph-layers', '1', '--steps-per-epoch', '1', '--mixed-unroll-steps', '1',
                    '--val-cases', '0', '--loss-nodes', '0']
            first = parse_args(['--model', 'graph_memory'] + argv + ['--epochs', '1'])
            resumed = parse_args(['--model', 'graph_memory'] + argv + ['--epochs', '2', '--resume', str(Path(directory)/'last.pt')])
            with patch('models.common.trainer.training_batch', return_value=(history, target, 1)):
                trainer.train(first, data, torch.device('cpu'))
                trainer.train(resumed, data, torch.device('cpu'))
            records = json.loads((Path(directory)/'training_log.json').read_text())
            self.assertEqual([row['total_updates'] for row in records], [1, 2])


if __name__ == '__main__':
    unittest.main()
