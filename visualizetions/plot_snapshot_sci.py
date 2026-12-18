# 正式图入口：导出或复用测试病例的预测，核对逐帧误差后批量画图，可选做模型对比。
"""Export test forecasts and publish formal V/Ca figures from this NeuralODE package."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import generate_visualizations as sci

ROOT = Path(__file__).resolve().parents[1]
TIMES = np.arange(502, 1001, 2)
CASES = {f'batch_{batch:03d}/sample{sample:02d}' for batch in range(22, 25) for sample in range(30)}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run(command, log, records):
    started = time.monotonic()
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    records.append({'argv': list(map(str, command)), 'log': str(log), 'exit_code': result.returncode,
                    'seconds': time.monotonic() - started})
    result.check_returncode()


def trajectories(report):
    if 'per_case' in report:
        pairs = [(f"{Path(row['batch']).stem}/sample{row['sample']:02d}", row['trajectory'])
                 for row in report['per_case']]
    else:
        clamp = report['policy']['feedback_clamp']
        pairs = [(row['case'], row['modes'][f'free_clamp{int(clamp)}']) for row in report['cases']]
    rows = dict(pairs)
    return rows


def comparison_plots(specifications, output, provenance):
    if not specifications:
        return
    output.mkdir(parents=True, exist_ok=True)
    models, summaries, reference = {}, {}, None
    for specification in specifications:
        label, filename = specification.split('=', 1)
        rows = trajectories(read(filename))
        ordered = [rows[case] for case in sorted(CASES)]
        for case, row in rows.items():
            if reference is not None:
                other = reference[case]
                for event in ('activation', 'deactivation'):
                    np.testing.assert_equal(row[event]['true_events'], other[event]['true_events'])
                np.testing.assert_allclose(row['windows']['500-1000']['hold_rmse_mv_nm'],
                                           other['windows']['500-1000']['hold_rmse_mv_nm'], rtol=1e-5, atol=1e-4)
        frames = np.asarray([row['frame_rmse_mv_nm'] for row in ordered])
        errors = np.asarray([row['windows']['500-1000']['rmse_mv_nm'] for row in ordered])
        models[label] = errors
        summaries[label] = {'cases': 90, 'frame_times_ms': TIMES.tolist(),
                            'frame_case_mean_rmse_mv_nm': frames.mean(0).tolist(),
                            'case_mean_rmse_mv_nm': errors.mean(0).tolist()}
        provenance.append({'label': label, 'metrics': str(Path(filename).resolve()), 'sha256': sha(filename)})
        reference = rows if reference is None else reference
    plt = sci.plt
    for filename, scales, labels in (
        ('error_comparison.png', [100 / 150, 100 / 1200], ('V NRMSE (%)', 'Ca NRMSE (%)')),
        ('error_rmse.png', [1, 1], ('V RMSE (mV)', 'Ca RMSE (nM)')),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(17, 6), constrained_layout=True)
        for label, summary in summaries.items():
            values = np.asarray(summary['frame_case_mean_rmse_mv_nm']) * scales
            for channel, axis in enumerate(axes):
                axis.plot(TIMES, values[:, channel], label=label, linewidth=2.4)
        for axis, ylabel in zip(axes, labels):
            axis.set(xlabel='Time (ms)', ylabel=ylabel, xlim=(500, 1000), ylim=(0, None))
            axis.grid(alpha=.25, linestyle='--', linewidth=.5)
        axes[0].legend(fontsize=14)
        figure.suptitle('90 paired test cases | Mean per-case spatial error at each frame', fontsize=22)
        figure.savefig(output / filename, dpi=150, bbox_inches='tight')
        plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(17, 6), constrained_layout=True)
    normalized = {label: values / [150, 1200] * 100 for label, values in models.items()}
    for channel, axis in enumerate(axes):
        maximum = max(values[:, channel].max() for values in normalized.values())
        bins = np.linspace(0, max(maximum * 1.001, 1e-8), 25)
        for label, values in normalized.items():
            axis.hist(values[:, channel], bins=bins, histtype='step', linewidth=2.3, label=label)
        axis.set(xlabel=f"{('V', 'Ca')[channel]} case NRMSE (%)", ylabel='Number of cases', xlim=(0, bins[-1]))
    axes[0].legend(fontsize=14)
    figure.suptitle('90 paired test cases | Full502-1000ms forecast error distribution', fontsize=22)
    figure.savefig(output / 'case_error_distribution.png', dpi=150, bbox_inches='tight')
    plt.close(figure)
    (output / 'summary.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--checkpoint', type=Path)
    inputs.add_argument('--reuse-predictions', type=Path, help='directory containing predictions/batch_022_sample00/rollout_selected.npz')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--model', choices=('pure', 'graph_memory', 'graph_memory_v1'), default='pure')
    parser.add_argument('--model-name', default='Pure ODE')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--cases', nargs='+', default=['batch_022/sample00', 'batch_022/sample01'])
    parser.add_argument('--work-dir', type=Path, required=True, help='new run directory for metadata and temporary figures; existing code is called directly')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/plots')
    parser.add_argument('--metrics-json', type=Path, help='optional completed test report to verify every forecast frame')
    parser.add_argument('--reference-metadata', type=Path, help='existing plot metadata whose shared color ranges are included')
    parser.add_argument('--comparison-report', action='append', default=[], metavar='NAME=PATH')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run through Slurm on server254')
    work, output = args.work_dir.resolve(), args.output_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    manifest = {'status': 'running', 'slurm_job_id': os.environ['SLURM_JOB_ID'],
                'command': sys.argv, 'cases': [], 'commands': [], 'comparison_reports': [],
                'checkpoint_sha256': sha(args.checkpoint) if args.checkpoint else None}
    prior = None
    if args.reuse_predictions:
        prior_path = next((args.reuse_predictions / name for name in ('manifest.json', 'export_manifest.json')
                           if (args.reuse_predictions / name).exists()), None)
        prior = read(prior_path) if prior_path else None
    if prior:
        manifest['checkpoint_sha256'] = prior.get('checkpoint_sha256')
    metrics = read(args.metrics_json) if args.metrics_json else None
    if metrics is not None:
        indexed_metrics = trajectories(metrics)
        if manifest['checkpoint_sha256']:
            np.testing.assert_equal(metrics['checkpoint_sha256'], manifest['checkpoint_sha256'])
        manifest['metrics_sha256'] = sha(args.metrics_json)
    paths, expected, field_limits, error_limits = {}, {}, np.array([[np.inf, -np.inf], [np.inf, -np.inf]]), np.zeros(2)
    if args.reference_metadata:
        style = read(args.reference_metadata)
        field_limits = np.array([style['field_limits_mv_nm'][channel] for channel in ('V', 'Ca')])
        error_limits = np.array([style['error_limits_percent'][channel] for channel in ('V', 'Ca')])
    started = time.monotonic()
    for case in args.cases:
        match = re.fullmatch(r'batch_(\d{3})/sample(\d{2})', case)
        batch, sample = map(int, match.groups())
        if args.checkpoint:
            run([sys.executable, '-B', '-u', str(ROOT / 'scripts/run.py'), '--model', args.model,
                 '--mode', 'rollout', '--checkpoint', str(args.checkpoint.resolve()), '--data-dir', str(args.data_dir.resolve()),
                 '--device', args.device, '--split', 'test', '--batch-index', str(batch - 22), '--sample', str(sample),
                 '--output-dir', str(work)], work / f'export_{batch}_{sample}.log', manifest['commands'])
        parent = work if args.checkpoint else args.reuse_predictions.resolve()
        short_name = f'b{batch:03d}_s{sample:02d}'
        npz = parent / 'predictions' / f'batch_{batch:03d}_sample{sample:02d}' / 'rollout_selected.npz'
        if not npz.exists():
            npz = parent / 'predictions' / f'{short_name}.npz'
        digest = sha(npz)
        if prior:
            recorded = next(row for row in prior['cases'] if row['case'] in (case, short_name))
            np.testing.assert_equal(recorded['npz_sha256'], digest)
        data = sci.load_npz_data(npz, args.model_name)
        np.testing.assert_array_equal(data['times_ms'], np.arange(500, 1001, 2))
        for channel in ('V', 'Ca'):
            np.testing.assert_array_equal(data[f'true_{channel}'][0], data[f'pred_{channel}'][0])
        errors = np.stack([np.sqrt(np.mean((data[f'pred_{channel}'][1:] - data[f'true_{channel}'][1:]) ** 2, axis=1)) * scale
                           for channel, scale in (('V', 1), ('Ca', 1e6))], axis=1)
        if metrics is not None:
            np.testing.assert_allclose(errors, indexed_metrics[case]['frame_rmse_mv_nm'], rtol=2e-5, atol=1e-4)
        expected[case] = errors[[49, 149, 249]] / [150, 1200] * 100
        for channel_index, (channel, scale) in enumerate((('V', 1), ('Ca', 1e6))):
            differences = np.abs(data[f'pred_{channel}'][[50, 150, 250]] - data[f'true_{channel}'][[50, 150, 250]])
            error_limits[channel_index] = max(error_limits[channel_index], float(differences.max()) / sci.NRMSE_DENOMINATORS[channel] * 100)
            fields = (data[f'true_{channel}'], data[f'pred_{channel}'])
            field_limits[channel_index, 0] = min(field_limits[channel_index, 0], min(values.min() for values in fields) * scale)
            field_limits[channel_index, 1] = max(field_limits[channel_index, 1], max(values.max() for values in fields) * scale)
        paths[case] = (npz, short_name)
        manifest['cases'].append({'case': case, 'npz_path': str(npz), 'npz_sha256': digest})
        del data, fields, differences, errors
    error_limits = np.maximum(np.ceil(error_limits), 1)
    staged, rows = work / 'figures', []
    for case, (npz, short_name) in paths.items():
        case_dir = staged / short_name
        run([sys.executable, '-B', '-u', str(source / 'generate_visualizations.py'), '--npz', str(npz),
             '--output-dir', str(case_dir), '--model-name', args.model_name, '--core-only',
             '--error-max-percent', *map(str, error_limits), '--field-limits-v', *map(str, field_limits[0]),
             '--field-limits-ca', *map(str, field_limits[1])], work / f'plot_{short_name}.log', manifest['commands'])
        metadata = read(case_dir / 'metadata.json')
        np.testing.assert_array_equal([row['time_ms'] for row in metadata['snapshots']], [600, 800, 1000])
        np.testing.assert_allclose([row['nrmse_percent_v_ca'] for row in metadata['snapshots']], expected[case], rtol=1e-10, atol=1e-10)
        for snapshot in metadata['snapshots']:
            rows.append({'case': case, 'time_ms': snapshot['time_ms'],
                         'v_nrmse_percent': snapshot['nrmse_percent_v_ca'][0], 'ca_nrmse_percent': snapshot['nrmse_percent_v_ca'][1],
                         'v_rmse_mv': snapshot['nrmse_percent_v_ca'][0] * 1.5, 'ca_rmse_nm': snapshot['nrmse_percent_v_ca'][1] * 12,
                         'forecast_v_nrmse_percent': metadata['forecast_nrmse_percent_v_ca'][0],
                         'forecast_ca_nrmse_percent': metadata['forecast_nrmse_percent_v_ca'][1]})
        print(f'Checked formal figures: {case}', flush=True)
    previous_table = output / 'snapshot_errors.csv'
    if previous_table.exists():
        manifest['previous_snapshot_errors_sha256'] = sha(previous_table)
        with previous_table.open(encoding='utf-8-sig', newline='') as stream:
            rows.extend(row for row in csv.DictReader(stream) if row['case'] not in paths)
        rows.sort(key=lambda row: (row['case'], float(row['time_ms'])))
    with (staged / 'snapshot_errors.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparison_plots(args.comparison_report, staged / 'comparison', manifest['comparison_reports'])
    output.mkdir(parents=True, exist_ok=True)
    for path in staged.rglob('*'):
        if path.is_file():
            destination = (work / 'metadata' if path.name == 'metadata.json' else output) / path.relative_to(staged)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.replace(destination)
    for path in sorted(staged.rglob('*'), reverse=True):
        if path.is_dir():
            path.rmdir()
    staged.rmdir()
    manifest.update(status='completed', seconds=time.monotonic() - started,
                    source_sha256={str(path): sha(path) for path in source.glob('*.py')},
                    output_dir=str(output), shared_error_limits_percent_v_ca=error_limits.tolist(),
                    shared_field_limits_mv_nm=field_limits.tolist())
    (work / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'completed', 'output_dir': str(output), 'cases': len(paths)}), flush=True)


if __name__ == '__main__':
    main()
