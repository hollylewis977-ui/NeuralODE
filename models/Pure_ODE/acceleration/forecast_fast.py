# 快速推理入口：用融合核后端对一个病例做固定窗口预测并计时（主线不调用）。
"""Fixed-window Pure inference using fused kernels and captured Heun1ms."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from configs.data_loader import load_data, save_json, sha256
from models.Pure_ODE.acceleration.fast_inference import FastPureForecast
from models.common.trainer import load_checkpoint
from models.Pure_ODE.forecast_window import observed_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--batch-index', type=int, default=0)
    parser.add_argument('--sample', type=int, default=0)
    parser.add_argument('--start-ms', type=float, default=502.)
    parser.add_argument('--end-ms', type=float, default=2000.)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda')
    model, scaler, _ = load_checkpoint(args.checkpoint, device)
    data = load_data(args.data_dir, device)
    path = data[args.split][args.batch_index]
    history = observed_history(data['cache'].get(path), args.sample, scaler, device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    engine = FastPureForecast(model, history, data['coords'], data['adjacency'])
    prepare_seconds = time.perf_counter() - start
    for _ in range(args.warmup):
        prediction = engine(history)
    times = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        prediction = engine(history)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    full_times = np.arange(502., 2002., 2.)
    selected = (full_times >= args.start_ms) & (full_times <= args.end_ms)
    physical = scaler.decode(prediction[0].cpu().numpy())[selected]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / 'forecast_selected.npz', times_ms=full_times[selected],
             coords=data['coords_physical'], pred_v=physical[..., 0], pred_ca=physical[..., 1])
    metadata = {'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': sha256(args.checkpoint),
                'job_id': os.environ['SLURM_JOB_ID'], 'gpu': torch.cuda.get_device_name(),
                'split': args.split, 'batch': path.name, 'sample': args.sample,
                'observed_ms': [0, 500], 'computed_future_ms': [502, 2000],
                'requested_times_ms': full_times[selected].tolist(), 'nodes': data['nodes'],
                'training_model_config': model.config(), 'normalization': scaler.state_dict(),
                'deployment': {'solver': 'heun', 'step_ms': 1., 'rhs_calls': 3000,
                               'backend': 'four fused Triton kernels and full CUDA graph',
                               'dot_precision': 'tf32x3', 'original_weights': True,
                               'learned_student_predictor': False},
                'output_units': {'voltage': 'mV', 'calcium': 'mM'}, 'truth_exported': False,
                'engine_prepare_seconds': prepare_seconds, 'warmup_repeats': args.warmup,
                'timing_seconds': times, 'mean_seconds': float(np.mean(times)),
                'median_seconds': float(np.median(times)), 'p95_seconds': float(np.percentile(times, 95)),
                'max_seconds': float(np.max(times)),
                'timing_includes': 'full251-frame encoder+750 frames+independent output clone',
                'timing_excludes': 'IO,H2D,D2H,export,engine preparation,JIT,capture'}
    save_json(args.output_dir / 'forecast_metadata.json', metadata)
    data['cache'].close()
    print(json.dumps({'output_dir': str(args.output_dir), 'mean_seconds': metadata['mean_seconds'],
                      'max_seconds': metadata['max_seconds'], 'engine_prepare_seconds': prepare_seconds,
                      'future_solver': 'heun1ms', 'original_ode_weights': True}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
