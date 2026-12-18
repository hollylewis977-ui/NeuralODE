# 轨迹检索代理器的预测入口：对一个病例导出预测并计时（主线不调用）。
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from configs.data_loader import NpzBatch, sha256
from models.surrogates.kernel.latent_kernel import load_latent_kernel
from models.common.host_runtime import HostTrajectoryForecast


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description='Original ODE history encoder plus frozen training-trajectory kernel forecasting.')
    parser.add_argument('--trajectory-checkpoint', type=Path, required=True)
    parser.add_argument('--encoder-checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--batch', default='batch_022.npz')
    parser.add_argument('--sample', type=int, default=2)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--start-ms', type=float, default=502.)
    parser.add_argument('--end-ms', type=float, default=2000.)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    started = time.perf_counter()
    model, scaler, info = load_latent_kernel(args.trajectory_checkpoint, args.encoder_checkpoint)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    batch = NpzBatch(args.data_dir / args.batch)
    history_cpu = torch.from_numpy(scaler.encode(batch.fields(args.sample, 0, 251))[None]).clone()
    history = history_cpu.cuda()
    started = time.perf_counter()
    model.prepare(history)
    for _ in range(3):
        prediction = model(history)
    torch.cuda.synchronize()
    prepare_seconds = time.perf_counter() - started
    gpu_seconds = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        prediction = model(history)
        torch.cuda.synchronize()
        gpu_seconds.append(time.perf_counter() - started)
    started = time.perf_counter()
    host = HostTrajectoryForecast(model, history_cpu)
    host_prepare_seconds = time.perf_counter() - started
    host_seconds = []
    for _ in range(3):
        started = time.perf_counter()
        cpu_output = host(history_cpu)
        host_seconds.append(time.perf_counter() - started)
    difference = cpu_output.cuda().double() - prediction.double()
    indices, weights = model.select(history)
    full_times = np.arange(502., 2002., 2.)
    selected = (full_times >= args.start_ms) & (full_times <= args.end_ms)
    physical = scaler.decode(cpu_output[0].numpy())[selected]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / 'forecast_selected.npz', times_ms=full_times[selected],
             coords=np.asarray(batch.array('x_uni')[args.sample]), pred_v=physical[..., 0], pred_ca=physical[..., 1])
    metadata = {'model_type': info['model_type'], 'batch': args.batch, 'sample': args.sample,
                'job_id': os.environ.get('SLURM_JOB_ID'), 'gpu': torch.cuda.get_device_name(),
                'trajectory_checkpoint': str(args.trajectory_checkpoint.resolve()),
                'trajectory_metadata_sha256': sha256(args.trajectory_checkpoint / 'metadata.pt'),
                'encoder_checkpoint': str(args.encoder_checkpoint.resolve()),
                'encoder_sha256': sha256(args.encoder_checkpoint / 'encoder.pt'),
                'metric_sha256': sha256(args.encoder_checkpoint / 'metric.pt'),
                'policy_sha256': sha256(args.encoder_checkpoint / 'policy.pt'),
                'original_ode_reference_sha256': info['original_ode_reference_sha256'],
                'mix': model.mix, 'neighbors': [info['training_cases'][int(index)] for index in indices.cpu()],
                'weights': weights.cpu().tolist(), 'observed_ms': [0, 500], 'computed_future_ms': [502, 2000],
                'requested_times_ms': full_times[selected].tolist(), 'nodes': model.base.node_count,
                'normalization': scaler.state_dict(), 'output_units': {'voltage': 'mV', 'calcium': 'mM'},
                'query_future_read': False, 'truth_exported': False, 'bundled_original_encoder_used': True,
                'training_trajectory_parameters_used': True, 'external_ode_checkpoint_loaded': False,
                'model_load_seconds': load_seconds, 'encoder_and_warmup_seconds': prepare_seconds,
                'gpu_seconds': gpu_seconds, 'host_seconds': host_seconds, 'host_prepare_seconds': host_prepare_seconds,
                'gpu_mean_ms': float(np.mean(gpu_seconds) * 1000), 'gpu_max_ms': float(max(gpu_seconds) * 1000),
                'host_mean_ms': float(np.mean(host_seconds) * 1000), 'host_max_ms': float(max(host_seconds) * 1000),
                'host_gpu_max_difference': float(difference.abs().max()),
                'host_gpu_rms_difference': float(difference.square().mean().sqrt()),
                'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                'timing_includes': 'complete251-frame original history encoding, GPU mixed distance search, full750-frame double-field decode, owned output; host timing additionally includes CPU copy/H2D/D2H',
                'timing_excludes': 'model loading, JIT/graph preparation, diskIO, normalization and export'}
    (args.output_dir / 'forecast_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    batch.close()
    print(json.dumps({key: metadata[key] for key in ('gpu_mean_ms', 'gpu_max_ms', 'host_mean_ms', 'host_max_ms', 'model_load_seconds', 'encoder_and_warmup_seconds')}), flush=True)


if __name__ == '__main__':
    main()
