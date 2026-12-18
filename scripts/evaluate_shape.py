# 形状评估入口：算激活区域的 Dice 和边界距离，并画场图（主线不调用）。
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy.spatial import cKDTree

from configs.data_loader import load_data, save_json, sha256
from configs.metrics import aggregate_metrics, case_report, forecast_tensors, split_cases, threshold_of
from models.common.trainer import load_checkpoint


def shape_metrics(truth, prediction, coords, edges, threshold):
    true_active, pred_active = truth[..., 0] >= threshold, prediction[..., 0] >= threshold
    intersection = (true_active & pred_active).sum(1)
    denominator = true_active.sum(1) + pred_active.sum(1)
    dice = np.divide(2*intersection, denominator, out=np.ones(len(truth), dtype=float), where=denominator > 0)
    rows, cols = edges
    distances, missing, spurious, both_empty = [], 0, 0, 0
    for frame in range(24, len(truth), 25):
        true_edge = true_active[frame, rows] != true_active[frame, cols]
        pred_edge = pred_active[frame, rows] != pred_active[frame, cols]
        true_nodes = np.unique(np.concatenate((rows[true_edge], cols[true_edge])))
        pred_nodes = np.unique(np.concatenate((rows[pred_edge], cols[pred_edge])))
        if not len(true_nodes) or not len(pred_nodes):
            missing += bool(len(true_nodes) and not len(pred_nodes))
            spurious += bool(len(pred_nodes) and not len(true_nodes))
            both_empty += not len(true_nodes) and not len(pred_nodes)
            continue
        forward = cKDTree(coords[true_nodes]).query(coords[pred_nodes])[0].mean()
        reverse = cKDTree(coords[pred_nodes]).query(coords[true_nodes])[0].mean()
        distances.append(float((forward + reverse) / 2))
    return {'activation_dice_mean': float(dice.mean()), 'activation_dice_by_frame': dice.tolist(),
            'true_active_fraction': float(true_active.mean()), 'predicted_active_fraction': float(pred_active.mean()),
            'boundary_mean_distance_reference_units': float(np.mean(distances)) if distances else None,
            'boundary_valid_frames': len(distances), 'boundary_missing_frames': missing,
            'boundary_spurious_frames': spurious, 'boundary_both_empty_frames': both_empty,
            'boundary_definition': 'symmetric mean Euclidean distance between threshold-crossing edge vertices; every 50ms; not geodesic distance'}


def summarize(items):
    result = aggregate_metrics(items)
    result['activation_dice_mean'] = float(np.mean([row['shape']['activation_dice_mean'] for row in items]))
    distances = [row['shape']['boundary_mean_distance_reference_units'] for row in items
                 if row['shape']['boundary_mean_distance_reference_units'] is not None]
    result['boundary_mean_distance_reference_units'] = float(np.mean(distances)) if distances else None
    for name in ('boundary_valid_frames', 'boundary_missing_frames', 'boundary_spurious_frames'):
        result[name] = sum(row['shape'][name] for row in items)
    for event in ('activation', 'deactivation'):
        counts = {key: sum(row['trajectory'][event][key] for row in items)
                  for key in ('true_events', 'predicted_events', 'matched_events', 'false_events', 'missed_events',
                              'true_repeated_nodes', 'predicted_repeated_nodes')}
        denominator = counts['true_events'] + counts['predicted_events']
        counts['f1'] = 2 * counts['matched_events'] / denominator if denominator else None
        result[event] = counts
    result['windows_rmse_mv_nm'] = {
        key: np.mean([row['trajectory']['windows'][key]['rmse_mv_nm'] for row in items], axis=0).tolist()
        for key in items[0]['trajectory']['windows']}
    result['front_rmse_mv_nm'], result['front_valid_cases'] = {}, {}
    for key in items[0]['trajectory']['front']:
        values = [row['trajectory']['front'][key]['rmse_mv_nm'] for row in items
                  if row['trajectory']['front'][key]['rmse_mv_nm'][0] is not None]
        result['front_rmse_mv_nm'][key] = np.mean(values, axis=0).tolist() if values else [None, None]
        result['front_valid_cases'][key] = len(values)
    # Fixed before training: field/front errors plus activation, recovery, and active-region shape.
    result['selection_score'] = (result['v_nrmse'] + result['ca_nrmse'] + result['front_v_nrmse']
                                 + result['front_ca_nrmse'] + 1-result['activation_dice_mean']
                                 + 1-(result['activation']['f1'] or 0) + 1-(result['deactivation']['f1'] or 0))
    return result


def plot_fields(coords, truth, prediction, scaler, destination, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    actual, predicted = scaler.decode(truth), scaler.decode(prediction)
    for channel, label, scale, limits in ((0, 'V_mV', 1., (-100., 50.)), (1, 'Ca_nM', 1e6, (0., 1200.))):
        figure, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
        for column, time_ms in enumerate((600, 800, 1000)):
            frame = (time_ms-502)//2
            for row, (description, values) in enumerate((('Truth', actual), ('Prediction', predicted))):
                scatter = axes[row, column].scatter(coords[:, 0], coords[:, 1], c=values[frame, :, channel]*scale,
                                                    s=2, linewidths=0, cmap='turbo', vmin=limits[0], vmax=limits[1])
                axes[row, column].set_title(f'{description} {time_ms} ms')
                axes[row, column].set_aspect('equal')
                axes[row, column].set_axis_off()
        figure.colorbar(scatter, ax=axes, label=label)
        figure.suptitle(name)
        figure.savefig(destination/f'{name}_{label}.png', dpi=160)
        plt.close(figure)


def save_rollout(coords, observed, truth, prediction, scaler, destination, name):
    last = scaler.decode(observed[-1:])
    actual = np.concatenate((last, scaler.decode(truth)))[::10]
    predicted = np.concatenate((last, scaler.decode(prediction)))[::10]
    np.savez(destination/f'{name}_rollout.npz', times_ms=np.arange(500, 1001, 20, dtype=np.float32),
             coords=coords.astype(np.float32), true_v=actual[..., 0].astype(np.float32),
             pred_v=predicted[..., 0].astype(np.float32), true_ca=actual[..., 1].astype(np.float32),
             pred_ca=predicted[..., 1].astype(np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--cases', type=int, default=12)
    parser.add_argument('--seed', type=int, default=20261001)
    parser.add_argument('--plots', type=int, default=2)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        print('Run through Slurm', file=sys.stderr)
        return 1
    started = time.monotonic()
    device = torch.device('cuda')
    model, scaler, policy = load_checkpoint(args.checkpoint, device)
    data = load_data(args.data_dir, device)
    cases = split_cases(data, args.split, 0, args.seed)
    if args.cases:
        if args.split == 'val':
            chosen = np.random.default_rng(args.seed).choice(len(cases), min(args.cases, len(cases)), replace=False)
            cases = [cases[index] for index in chosen]
        else:
            cases = cases[:args.cases]
    edges = data['adjacency'].coalesce().indices().cpu().numpy()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'slurm_job_id': os.environ['SLURM_JOB_ID'], 'split': args.split,
              'seed': args.seed, 'checkpoint_sha256': sha256(args.checkpoint), 'model': model.config(),
              'policy': policy, 'observed_ms': [0, 500], 'predicted_ms': [502, 1000], 'per_case': []}
    with torch.no_grad():
        for index, (path, sample) in enumerate(cases):
            observed, target, predicted = forecast_tensors(model, data['cache'].get(path), sample, data, scaler, device)
            metrics, trajectory = case_report(observed, target, predicted, scaler)
            truth, forecast = target[0].cpu().numpy(), predicted[0].cpu().numpy()
            shape = shape_metrics(truth, forecast, data['coords_physical'], edges, threshold_of(scaler))
            report['per_case'].append({'batch': path.name, 'sample': sample, **metrics, 'trajectory': trajectory, 'shape': shape})
            if index < args.plots:
                name = f'{path.stem}_s{sample:02d}'
                plot_fields(data['coords_physical'], truth, forecast, scaler, args.output_dir, name)
                save_rollout(data['coords_physical'], observed[0].cpu().numpy(), truth, forecast, scaler, args.output_dir, name)
            save_json(args.output_dir/'metrics.json', report)
            print(f'{index+1}/{len(cases)} {path.stem}/{sample} V={metrics["v_rmse_mv"]:.3f} Ca={metrics["ca_rmse_mm"]*1e6:.3f} Dice={shape["activation_dice_mean"]:.4f}', flush=True)
    report.update(status='completed', summary=summarize(report['per_case']), seconds=time.monotonic()-started)
    save_json(args.output_dir/'metrics.json', report)
    print(report['summary'], flush=True)
    data['cache'].close()


if __name__ == '__main__':
    sys.exit(main())
