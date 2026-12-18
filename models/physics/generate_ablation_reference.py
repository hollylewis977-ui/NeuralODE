"""Generate a common CRN prefix and the requested intervention trajectories."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        print('Execution requires a server254 Slurm allocation', file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch', default='batch_000.npz')
    parser.add_argument('--sample', type=int, default=0)
    parser.add_argument('--branches', nargs='+', choices=['none', 'ring', 'gap'],
                        default=['none', 'ring', 'gap'])
    parser.add_argument('--event-ms', type=int, default=700)
    parser.add_argument('--end-ms', type=int, default=1000)
    parser.add_argument('--geometry-path', type=Path)
    parser.add_argument('--loader-root', type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    root, output = args.project_root.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    generator_path = root / 'code/DATASET/total_generator_normalize_v10.py'
    geometry_path = args.geometry_path or root / 'NeuralODE/models/Pure_ODE/controlled_ablation.py'
    loader_root = args.loader_root or root / 'archive/millisecond_distillation_cvode_20261104/session_018/source/project'
    source_paths = [Path(__file__).resolve(), generator_path, geometry_path,
                    loader_root / 'configs/data_loader.py']
    source_hashes = {str(path): sha256(path) for path in source_paths}
    generator = load_module('ablation_original_crn_v10', generator_path)
    import numpy as np
    from numba.typed import List
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    geometry = load_module('ablation_control_geometry', geometry_path)
    sys.path.insert(0, str(loader_root))
    from configs.data_loader import NpzBatch

    dt, sample_steps = .02, 100
    batch_path = root / 'dataset' / args.batch
    batch_id = int(batch_path.stem.split('_')[-1])
    split = 'train' if batch_id < 20 else 'val' if batch_id < 22 else 'test'
    batch = NpzBatch(batch_path)
    initial = np.array(batch.array('full_init')[args.sample].reshape(-1, 21), copy=True)
    coords = np.array(batch.array('x_uni')[args.sample], copy=True)
    data_stat = {'bytes': batch_path.stat().st_size, 'mtime_ns': batch_path.stat().st_mtime_ns}
    original_prefix = batch.fields(args.sample, 0, args.event_ms // 2 + 1)
    model = generator.Courtemanche1998()
    neighbors = generator.build_neighbor_map(coords, np.array(((40., 40.), (80., 40.),
        (40., 80.), (80., 80.)), dtype=np.float32), 7., k=7, k_search=24)
    rows = np.repeat(np.arange(len(coords)), [len(value) for value in neighbors])
    cols = np.concatenate([np.asarray(value) for value in neighbors])
    offsets = np.r_[0, np.cumsum([len(value) for value in neighbors])]
    edges = np.stack((rows, cols))
    np.save(output / 'coords.npy', coords)
    np.savez(output / 'graph.npz', edge_index=edges,
             neighbors=np.stack([np.asarray(value) for value in neighbors]))
    initial_hash = hashlib.sha256(initial.tobytes(order='C')).hexdigest()
    checks = {}
    report = {'status': 'running', 'job_id': os.environ['SLURM_JOB_ID'],
        'case': [args.batch, args.sample], 'split': split, 'nodes': len(coords),
        'state_variables': model.var_names, 'state_dtype': str(initial.dtype),
        'initial_state_sha256': initial_hash, 'source_sha256': source_hashes,
        'data_path': str(batch_path), 'data_before': data_stat,
        'parameters_sha256': hashlib.sha256(model.params.tobytes()).hexdigest(),
        'reference_protocol': {'input_history_ms': [0, 500], 'event_ms': args.event_ms,
            'end_ms': args.end_ms, 'step_ms': dt, 'sample_ms': 2,
            'operator': 'Original V diffusion .08 per retained edge, clip[-100,50], ionic RK4',
            'new_cohort_observations': 'Generated prefix; saved v10 fields only compared, never spliced',
            'branch_state': 'Same complete unquantized21state at event, no reset of surviving state',
            'lesion_semantics': 'Ideal insulating annulus; lesion nodes isolated, ionic state still evolves; lesion values excluded from survival-domain scoring',
            'learned_h_H_used': False, 'AI_model_forward_calls': 0,
            'field_channels': ['V_mV', 'Ca_mM'], 'field_dtype': 'float32',
            'reference_only': True, 'full750_protocol_completed': False,
            'training_or_AI_accuracy_assessed': False},
        'checks': checks, 'branches': {}, 'progress': {}, 'numba_threads': generator.numba.get_num_threads()}

    def publish(status='running'):
        report.update(status=status, seconds_total=time.perf_counter() - started)
        (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False,
            allow_nan=False) + '\n', encoding='utf-8')
        (output / 'progress.json').write_text(json.dumps({'status': status,
            'job_id': report['job_id'], 'progress': report['progress'],
            'seconds_total': report['seconds_total']}, indent=2) + '\n', encoding='utf-8')

    def topology(name, gap):
        record = geometry.annulus_mask(coords, edges, center=(40., 40.), radius_mm=12.,
            width_mm=2.5, gap_degrees=gap, gap_center_degrees=0.)
        kept = record['edge_keep']
        cut_neighbors = List([np.asarray(cols[offsets[index]:offsets[index + 1]][
            kept[offsets[index]:offsets[index + 1]]], dtype=np.int64) for index in range(len(coords))])
        # Preserve the original .08 edge rate; the generator uses remaining degree.
        directory = output / name
        directory.mkdir(exist_ok=True)
        np.savez(directory / 'control.npz', node_mask=record['node_mask'], edge_keep=kept,
            segment_intersection=record['segment_intersection'])
        alive = ~record['node_mask']
        alive_name = 'alive_closed_ring.npy' if name == 'ring' else 'alive_gap20deg_ring.npy'
        np.save(output / alive_name, alive)
        matrix = coo_matrix((np.ones(int(kept.sum())), (rows[kept], cols[kept])),
                            shape=(len(coords), len(coords))).tocsr()
        count, labels = connected_components(matrix[alive][:, alive], directed=True, connection='weak')
        radius = np.linalg.norm(coords.astype(np.float64) - np.array([40., 40.]), axis=1)
        inner = labels[(radius[alive] < 10.75)]
        outer = labels[(radius[alive] > 13.25)]
        route = bool(np.intersect1d(np.unique(inner), np.unique(outer)).size)
        details = {'geometry': record['spec'], 'lesion_nodes': int(record['node_mask'].sum()),
            'original_edges': len(cols), 'retained_edges': int(kept.sum()),
            'removed_edges': int((~kept).sum()), 'surviving_weak_components': int(count),
            'inner_to_outer_weak_path': route,
            'edge_rate_per_ms': .08, 'degree_diagonal_recomputed': True}
        checks[name + '_constant_derivative_zero'] = bool(np.max(np.abs(
            generator.compute_laplacian(np.ones(len(coords), dtype=np.float32), cut_neighbors))) == 0)
        checks[name + '_no_incident_lesion_edge'] = bool(not np.any(
            record['node_mask'][rows[kept]] | record['node_mask'][cols[kept]]))
        checks[name + '_path_geometry'] = route if name == 'gap' else not route
        return cut_neighbors, details

    branch_maps = {}
    if 'none' in args.branches:
        branch_maps['none'] = neighbors
        report['branches']['none'] = {'lesion_nodes': 0, 'retained_edges': len(cols),
                                     'edge_rate_per_ms': .08}
    for name, gap in (('ring', 0.), ('gap', 20.)):
        if name in args.branches:
            branch_maps[name], report['branches'][name] = topology(name, gap)
    publish()
    generator.compute_laplacian(initial[:, 0], neighbors)
    generator.step_cells(initial.copy(), model.params, dt)
    report['prepare_seconds'] = time.perf_counter() - started
    prefix = np.lib.format.open_memmap(output / 'prefix.npy', mode='w+', dtype=np.float32,
        shape=(args.event_ms // 2 + 1, len(coords), 2))
    prefix[0] = initial[:, [0, 18]]
    np.save(output / 'prefix_times_ms.npy', np.arange(0., args.event_ms + 1., 2.))
    np.save(output / 'branch_times_ms.npy', np.arange(args.event_ms, args.end_ms + 1., 2.))

    def advance(state, graph, first_ms, last_ms, fields, label):
        step_count = round((last_ms - first_ms) / dt)
        sampled = 0
        began = time.perf_counter()
        for step in range(step_count):
            voltage = state[:, 0].copy()
            state[:, 0] = voltage + .08 * generator.compute_laplacian(voltage, graph) * dt
            state[:, 0] = np.clip(state[:, 0], -100., 50.)
            state = generator.step_cells(state, model.params, dt)
            if (step + 1) % sample_steps == 0:
                if not np.isfinite(state).all():
                    report['failure'] = {'branch': label, 'step': step + 1,
                        'time_ms': first_ms + (step + 1) * dt}
                    publish('failed_nonfinite')
                    return state, False
                fields[sampled] = state[:, [0, 18]]
                sampled += 1
                if sampled % 25 == 0:
                    fields.flush()
                    report['progress'] = {'branch': label, 'time_ms': first_ms + 2 * sampled,
                        'sampled_frames': sampled, 'phase_seconds': time.perf_counter() - began}
                    publish()
                    print('CRN_REFERENCE', label, first_ms + 2 * sampled,
                          time.perf_counter() - began, flush=True)
        fields.flush()
        report.setdefault('phase_seconds', {})[label] = time.perf_counter() - began
        return state, True

    state700, complete = advance(initial.copy(), neighbors, 0, args.event_ms, prefix[1:], 'prefix')
    if not complete:
        return 1
    np.save(output / 'state700.npy', state700)
    state700_hash = hashlib.sha256(state700.tobytes(order='C')).hexdigest()
    checks['event_field_matches_state'] = bool(np.array_equal(prefix[-1], state700[:, [0, 18]]))
    report['state700_sha256'] = state700_hash
    report['old_v10_prefix_comparison'] = {}
    with (output / 'old_v10_prefix_frames.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_ms', 'v_nrmse_percent', 'ca_nrmse_percent',
                         'v_max_absolute_mV', 'ca_max_absolute_nM'])
        denominator = np.array([150., .0012], dtype=np.float64)
        sums = np.zeros((2, 2), dtype=np.float64)
        maxima = np.zeros((2, 2), dtype=np.float64)
        counts = [0, 0]
        equal = [True, True]
        for frame in range(len(prefix)):
            quantized = prefix[frame].astype(np.float16).astype(np.float32)
            delta = quantized.astype(np.float64) - original_prefix[frame].astype(np.float64)
            squared = np.square(delta / denominator).sum(axis=0)
            maximum = np.abs(delta).max(axis=0)
            writer.writerow([frame * 2, *np.sqrt(squared / len(coords)) * 100.,
                             maximum[0], maximum[1] * 1e6])
            for index, upper in enumerate((500, args.event_ms)):
                if frame * 2 <= upper:
                    sums[index] += squared
                    maxima[index] = np.maximum(maxima[index], maximum)
                    counts[index] += len(coords)
                    equal[index] &= bool(np.array_equal(quantized, original_prefix[frame]))
        for index, upper in enumerate((500, args.event_ms)):
            report['old_v10_prefix_comparison'][f'0-{upper}'] = {
                'quantized_nrmse_percent_V_Ca': (np.sqrt(sums[index] / counts[index]) * 100.).tolist(),
                'maximum_absolute_mV_nM': (maxima[index] * np.array([1., 1e6])).tolist(),
                'quantized_bitwise_equal': equal[index],
                'comparison_only_not_admission_for_new_cohort': True}
    del original_prefix
    batch.close()
    for name, graph in branch_maps.items():
        directory = output / name
        directory.mkdir(exist_ok=True)
        filename = {'none': 'none.npy', 'ring': 'closed_ring.npy', 'gap': 'gap20deg_ring.npy'}[name]
        field = np.lib.format.open_memmap(output / filename, mode='w+', dtype=np.float32,
            shape=((args.end_ms - args.event_ms) // 2 + 1, len(coords), 2))
        field[0] = state700[:, [0, 18]]
        state = state700.copy()
        report['branches'][name]['starting_state_sha256'] = hashlib.sha256(state.tobytes(order='C')).hexdigest()
        checks[name + '_same_complete_start_state'] = report['branches'][name]['starting_state_sha256'] == state700_hash
        state, complete = advance(state, graph, args.event_ms, args.end_ms, field[1:], name)
        if not complete:
            return 1
        np.save(directory / 'state_end.npy', state)
        report['branches'][name].update(completed=True, field_shape=list(field.shape),
            field_path=str(output / filename), first_saved_ms=args.event_ms,
            last_saved_ms=args.end_ms, surviving_scoring_domain='Exclude node_mask for this control')
        del field, state
        publish()
    checks['source_files_unchanged'] = all(sha256(path) == digest for path, digest in source_hashes.items())
    checks['data_stat_unchanged'] = data_stat == {'bytes': batch_path.stat().st_size,
        'mtime_ns': batch_path.stat().st_mtime_ns}
    checks['state700_unchanged'] = hashlib.sha256(state700.tobytes(order='C')).hexdigest() == state700_hash
    report['outputs'] = {str(path.relative_to(output)): {'sha256': sha256(path), 'bytes': path.stat().st_size}
        for path in output.rglob('*') if path.is_file() and path.suffix in ('.npy', '.npz', '.csv')}
    report['passed_software_and_reference_integrity'] = all(checks.values())
    publish('completed' if all(checks.values()) else 'failed_checks')
    return 0 if all(checks.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
#end
