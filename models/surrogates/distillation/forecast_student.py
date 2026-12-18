# 学生预测入口：读学生 checkpoint，给定 0–500 ms 观测，输出之后的 V/Ca。
"""Forecast from an own student checkpoint after observing 0--500ms fields."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from configs.data_loader import NpzBatch, save_json, sha256
from models.surrogates.distillation.stateful_student import load_stateful_student


def predict_stateful(model, history, end_ms, window_ms=500.):
    """Carry the complete state between 10ms macro boundaries; emit 2ms fields."""
    frames = int((end_ms - 500.) // 2.)
    macro_steps, window_steps = (frames + 4) // 5, round(window_ms / 10.)
    state, blocks = model.initial_state(history), []
    for first in range(0, macro_steps, window_steps):
        state, block = model.rollout_state(state, min(window_steps, macro_steps - first))
        blocks.append(block)
    return torch.cat(blocks, dim=1)[:, :frames], state, 500. + 10. * macro_steps


@torch.inference_mode()
def main():
    if not os.environ.get('SLURM_JOB_ID'):
        print('Project execution requires a Slurm allocation on server254', file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--batch-index', type=int, default=0)
    parser.add_argument('--sample', type=int, default=0)
    parser.add_argument('--start-ms', type=float, default=502.)
    parser.add_argument('--end-ms', type=float, default=2000.)
    parser.add_argument('--window-ms', type=float, default=500.,
                        help='Stateful chunk size in ms, on the 10ms macro grid')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    started = time.perf_counter()
    inspected = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    stateful = inspected.get('model_config', {}).get('model_type') == 'stateful_macro10_student_v1'
    del inspected
    if stateful:
        model, scaler, saved = load_stateful_student(args.checkpoint)
    else:
        from models.surrogates.distillation.trajectory_student import load_student, HostTrajectoryForecast
        model, scaler, saved = load_student(args.checkpoint)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    files = sorted(args.data_dir.glob('batch_*.npz'))
    split_files = {'train': files[:20], 'val': files[20:22], 'test': files[22:25]}
    path = split_files[args.split][args.batch_index]
    batch = NpzBatch(path)
    history_cpu = torch.from_numpy(scaler.encode(batch.fields(args.sample, 0, 251))[None])
    history = history_cpu.cuda()
    def predict(value):
        return predict_stateful(model, value, args.end_ms, args.window_ms)[0] if stateful else model(value)
    torch.cuda.synchronize()
    started = time.perf_counter()
    prediction = predict(history)
    torch.cuda.synchronize()
    first_seconds = time.perf_counter() - started
    times = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        prediction = predict(history)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    transfer_times = []
    host_prepare_seconds = 0.
    if not stateful:
        started = time.perf_counter()
        host_engine = HostTrajectoryForecast(model, history_cpu)
        host_prepare_seconds = time.perf_counter() - started
    for _ in range(3):
        torch.cuda.synchronize()
        started = time.perf_counter()
        cpu_output = predict(history_cpu.cuda()).cpu().clone() if stateful else host_engine(history_cpu)
        torch.cuda.synchronize()
        transfer_times.append(time.perf_counter() - started)
    full_times = np.arange(502., 502. + 2. * cpu_output.shape[1], 2., dtype=np.float64)
    selected = (full_times >= args.start_ms) & (full_times <= args.end_ms)
    physical = scaler.decode(cpu_output[0].numpy())[selected]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / 'forecast_selected.npz', times_ms=full_times[selected],
             coords=np.asarray(batch.array('x_uni')[args.sample]),
             pred_v=physical[..., 0], pred_ca=physical[..., 1])
    metadata = {'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': sha256(args.checkpoint),
                'teacher_sha256': saved['teacher_sha256'], 'job_id': os.environ.get('SLURM_JOB_ID'),
                'gpu': torch.cuda.get_device_name(), 'batch': path.name, 'sample': args.sample,
                'observed_ms': [0, 500], 'computed_future_ms': [502., float(full_times[-1])],
                'requested_times_ms': full_times[selected].tolist(), 'nodes': model.node_count,
                'model_type': model.model_type if stateful else 'trajectory_student_v1',
                'config': saved['model_config'] if stateful else saved['config'],
                'window_ms': args.window_ms if stateful else None,
                'window_macro_steps': round(args.window_ms / 10.) if stateful else None,
                'complete_state_time_ms': 500. + 10. * ((cpu_output.shape[1] + 4) // 5) if stateful else None,
                'complete_state_continued_between_windows': stateful,
                'history_initializations_per_prediction': 1,
                'stateful_has_PCA': False if stateful else None,
                'normalization': scaler.state_dict(), 'output_units': {'voltage': 'mV', 'calcium': 'mM'},
                'truth_exported': False, 'teacher_weights_loaded': False, 'training_trajectories_loaded': False,
                'model_load_seconds': load_seconds, 'first_forward_seconds': first_seconds,
                'model_load_includes': 'Own checkpoint identity inspection and chosen loader; two cold reads, no teacher checkpoint',
                'timing_seconds': times, 'mean_seconds': float(np.mean(times)), 'max_seconds': float(np.max(times)),
                'ram_input_to_cpu_output_seconds': transfer_times,
                'host_engine_prepare_seconds': host_prepare_seconds,
                'timing_includes': ('251 history frames encoded once, complete learned state carried through all10ms macrosteps, '
                                    'all computed2ms full-grid fields' if stateful else
                                    '251 history frames, two graph layers, regional context, all750 full-grid future fields'),
                'ram_transfer_timing_includes': ('Normalized CPU history, H2D, history encoding, continuous NN rollout, '
                                                 'D2H and independent CPU tensor clone' if stateful else
                                                 'Existing HostTrajectoryForecast normalized CPU input/output path'),
                'ram_transfer_timing_excludes': 'Disk IO, model loading, physical normalization and export',
                'timing_excludes': 'model loading, disk IO, normalization, H2D/D2H, export; RAM transfer timing reported separately'}
    save_json(args.output_dir / 'forecast_metadata.json', metadata)
    batch.close()
    print(json.dumps({'output_dir': str(args.output_dir), 'mean_seconds': metadata['mean_seconds'],
                      'max_seconds': metadata['max_seconds'], 'first_forward_seconds': first_seconds,
                      'model_load_seconds': load_seconds, 'ram_input_to_cpu_output_seconds': transfer_times}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
