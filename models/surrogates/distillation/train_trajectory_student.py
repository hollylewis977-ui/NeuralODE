# 原版固定轨迹学生的完整600/60/90蒸馏：复用缓存、补齐教师、逐轮全量训练，冻结后完整测试。
"""Full-cohort training of the original 128-basis TrajectoryStudent."""
import argparse
from collections import OrderedDict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(run, cfg):
    sys.path.insert(0, cfg['teacher_code_root'])
    sys.path.insert(0, cfg['teacher_runtime_root'])
    from configs.data_loader import Scaler, load_data
    from models.fast_inference import FusedRHS
    from models.trainer import restore_model
    from reference_runtime import WholeGraph

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    saved = torch.load(cfg['teacher'], map_location='cpu', weights_only=False)
    teacher = restore_model(saved, 'cuda')[0].eval().requires_grad_(False)
    scaler = Scaler.from_state_dict(saved['normalization'])
    data = load_data(cfg['data_dir'], 'cuda')
    baseline = torch.load(cfg['legacy_student'], map_location='cpu', weights_only=False)
    basis = baseline['state_dict']['time_basis'].cuda()
    manifest = json.loads(Path(cfg['base_manifest']).read_text())
    paths = {path.name: path for path in data['train']}
    target_dir = run / 'teacher_targets'
    target_dir.mkdir(exist_ok=True)
    teacher._rhs = FusedRHS(teacher, data['coords'], data['adjacency'])

    def history(case):
        path = paths[case[0]]
        values = data['cache'].get(path).fields(case[1], 0, 251)
        return torch.from_numpy(scaler.encode(values)[None]).cuda()

    def target(observed, graph):
        predicted = graph(observed).clone()
        initial = teacher.initial_state(observed)
        coefficients = (predicted[0] - observed[0, -1]).permute(1, 2, 0) @ basis
        return {'teacher': coefficients.half().cpu(),
                'local': initial[0, :teacher.node_count, 2:].half().cpu(),
                'memory': teacher.global_state(initial)[0].half().cpu()}

    rows, started = [], time.perf_counter()
    with torch.inference_mode():
        first = next(row for row in manifest['cases'] if row['rk4_teacher'])
        observed = history(first['case'])
        graph = WholeGraph(teacher, observed, data['coords'], data['adjacency'], 'rk4', 1.)
        actual = target(observed, graph)
        reference = torch.load(Path(cfg['base_cache']) / first['file'], map_location='cpu', weights_only=False)
        difference = actual['teacher'].float() - reference['teacher'].float()
        field_rms = float((difference.square().mean() * (128 / 750)).sqrt())
        hidden_rms = {key: float((actual[key].float() - reference[key].float()).square().mean().sqrt())
                      for key in ('local', 'memory')}
        passed = field_rms <= .001 and max(hidden_rms.values()) <= .001
        save(run / 'teacher_admission.json', {'passed': passed, 'case': first['case'],
             'coefficient_reconstruction_rms': field_rms, 'hidden_rms': hidden_rms,
             'teacher_sha256': digest(cfg['teacher']), 'zero_optimizer_updates': True})
        if not passed:
            print('Teacher cache agreement failed', flush=True)
            return 1
        del actual, reference, difference
        for index, row in enumerate(manifest['cases'], 1):
            base = Path(cfg['base_cache']) / row['file']
            teacher_path = base if row['rk4_teacher'] else target_dir / row['file']
            if not row['rk4_teacher'] and not teacher_path.exists():
                value = target(history(row['case']), graph)
                temporary = teacher_path.with_suffix('.tmp')
                torch.save(value, temporary)
                os.replace(temporary, teacher_path)
                del value
            rows.append({'case': row['case'], 'base': str(base), 'teacher': str(teacher_path),
                         'reused_teacher': row['rk4_teacher']})
            save(run / 'progress.json', {'stage': 'teacher_targets', 'cases': index, 'total': 600,
                                        'seconds': time.perf_counter() - started})
            print(f'TARGET {index}/600 reused={row["rk4_teacher"]}', flush=True)
    save(run / 'cache_manifest.json', {'teacher_sha256': digest(cfg['teacher']), 'cases': rows,
         'counts': {'train': len(rows), 'reused_teacher': sum(row['reused_teacher'] for row in rows)},
         'seconds': time.perf_counter() - started})
    data['cache'].close()
    return 0


def setup(cfg):
    from configs.data_loader import Scaler, load_data, set_seed
    from models.common.trainer import restore_model
    from models.surrogates.distillation.trajectory_student import TrajectoryStudent

    set_seed(cfg['seed'])
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    data = load_data(cfg['data_dir'], 'cuda')
    saved = torch.load(cfg['teacher'], map_location='cpu', weights_only=False)
    teacher = restore_model(saved, 'cuda')[0].eval()
    old = torch.load(cfg['legacy_student'], map_location='cpu', weights_only=False)
    state = old['state_dict']
    model = TrajectoryStudent(teacher, data['coords'], data['adjacency'],
                              state['time_basis'].cuda(), state['history_basis'].cuda()).cuda()
    return model, data, Scaler.from_state_dict(saved['normalization']), saved, old


def prediction(model, observed, coords, adjacency, steps):
    return model(observed)


def cases(data, split):
    return [(path.name, sample) for path in data[split]
            for sample in range(data['cache'].get(path).shape[0])]


def train(run, cfg):
    from configs.data_loader import set_seed
    from models.common.long_horizon import evaluate
    from models.surrogates.distillation.trajectory_student import load_student

    model, data, scaler, teacher, old = setup(cfg)
    records = json.loads((run / 'cache_manifest.json').read_text())['cases']
    cache = OrderedDict()

    def entry(index):
        if index not in cache:
            row = records[index]
            value = torch.load(row['base'], map_location='cpu', weights_only=False)
            if row['teacher'] != row['base']:
                value.update(torch.load(row['teacher'], map_location='cpu', weights_only=False))
            cache[index] = value
            if len(cache) > 16:
                cache.popitem(last=False)
        cache.move_to_end(index)
        return {key: value.cuda().float() for key, value in cache[index].items()}

    report = {'status': 'training', 'job_id': os.environ['SLURM_JOB_ID'], 'registration': cfg,
              'counts': {split: len(cases(data, split)) for split in ('train', 'val', 'test')},
              'epochs': [], 'teacher_sha256': digest(cfg['teacher'])}
    with torch.no_grad():
        bias = []
        for row in records:
            value = torch.load(row['base'], map_location='cpu', weights_only=False)
            bias.append(value['truth'].float().mean(0))
        model.head[-1].bias.copy_(torch.stack(bias).mean(0).flatten().cuda())
    inherited = list(model.state_encoder.parameters()) + list(model.graph_layers.parameters()) + list(model.context_to_local.parameters())
    inherited_ids = {id(parameter) for parameter in inherited}
    optimizer = torch.optim.AdamW([{'params': inherited, 'lr': 2e-5},
        {'params': [parameter for parameter in model.parameters() if id(parameter) not in inherited_ids], 'lr': 1e-3}], weight_decay=1e-5)
    best, start_epoch = float('inf'), 0

    def payload(epoch):
        return {'model_type': 'trajectory_student_v1', 'state_dict': model.state_dict(),
                'teacher_config': teacher['model_config'], 'normalization': scaler.state_dict(),
                'config': old['config'], 'teacher_sha256': report['teacher_sha256'],
                'updates': epoch * 600, 'epoch': epoch, 'optimizer': optimizer.state_dict(),
                'seed': cfg['seed'], 'train_case_ids': [row['case'] for row in records],
                'full_cohort_registration': cfg, 'best_score': best}

    if (run / 'last.pt').exists():
        last = torch.load(run / 'last.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(last['state_dict'])
        optimizer.load_state_dict(last['optimizer'])
        start_epoch, best = last['epoch'], last['best_score']
        report = json.loads((run / 'report.json').read_text())
    else:
        values = entry(0)
        model.train()
        coefficients, local, memory = model.coefficients(values['features'], values['field'])
        smoke_loss = .5 * (coefficients - values['teacher']).square().mean() * (128 / 750)
        smoke_loss = smoke_loss + .5 * (coefficients - values['truth']).square().mean() * (128 / 750)
        smoke_loss = smoke_loss + .01 * ((local - values['local']).square().mean() + (memory - values['memory']).square().mean())
        smoke_loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        checks = {'cohort_600_60_90': list(report['counts'].values()) == [600, 60, 90],
                  'finite_loss': bool(torch.isfinite(smoke_loss)),
                  'finite_gradients': all(bool(torch.isfinite(value).all()) for value in gradients),
                  'nonzero_gradient': any(bool(value.ne(0).any()) for value in gradients)}
        optimizer.zero_grad(set_to_none=True)
        torch.save(payload(0), run / 'initial.pt')
        restored, _, _ = load_student(run / 'initial.pt')
        with torch.no_grad():
            left = model.coefficients(values['features'], values['field'])[0]
            right = restored.coefficients(values['features'], values['field'])[0]
        checks['checkpoint_reload_equal'] = bool(torch.equal(left, right))
        save(run / 'student_admission.json', {'passed': all(checks.values()), 'checks': checks,
             'optimizer_updates': 0, 'loss': float(smoke_loss.detach())})
        del restored, left, right, values, coefficients, local, memory, smoke_loss, gradients
        if not all(checks.values()):
            print('Student admission failed', flush=True)
            return 1
        save(run / 'report.json', report)

    for epoch in range(start_epoch + 1, cfg['epochs'] + 1):
        order = np.random.default_rng(cfg['seed'] + epoch).permutation(600).tolist()
        model.train()
        torch.set_float32_matmul_precision('high')
        losses, started = [], time.perf_counter()
        for number, index in enumerate(order, 1):
            update = (epoch - 1) * 600 + number
            set_seed(cfg['seed'] + update)
            values = entry(index)
            optimizer.zero_grad(set_to_none=True)
            coefficients, local, memory = model.coefficients(values['features'], values['field'])
            kd = (coefficients - values['teacher']).square().mean() * (128 / 750)
            gt = (coefficients - values['truth']).square().mean() * (128 / 750)
            state = (local - values['local']).square().mean() + (memory - values['memory']).square().mean()
            loss = state if update <= 250 else .5 * kd + .5 * gt + .01 * state
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            progress = {'stage': 'student', 'epoch': epoch, 'case_number': number, 'cases_per_epoch': 600,
                        'updates': update, 'case': records[index]['case'], 'loss': losses[-1], 'gradient_norm': float(norm)}
            save(run / 'progress.json', progress)
            if number % 30 == 0:
                print('TRAIN', json.dumps(progress), flush=True)
            del coefficients, local, memory, kd, gt, state, loss, values
        torch.set_float32_matmul_precision('highest')
        result = evaluate(model, data, scaler, 'cuda', cases(data, 'val'), predictor=prediction, physical_scoring=True)
        save(run / f'validation_epoch{epoch:03d}.json', result)
        score = max(result['summary']['1500-2000'][key] for key in ('v_nrmse', 'ca_nrmse'))
        if score < best:
            best = score
            torch.save(payload(epoch), run / 'best.pt')
        report['epochs'].append({'epoch': epoch, 'updates': epoch * 600,
            'completed_cases': [records[index]['case'] for index in order], 'unique_cases': len(set(order)),
            'validation_cases': result['cases'], 'selection_score': score,
            'mean_training_loss': float(np.mean(losses)), 'seconds': time.perf_counter() - started})
        torch.save(payload(epoch), run / 'last.pt')
        save(run / 'report.json', report)
        print(f'EPOCH {epoch}/{cfg["epochs"]} full600/full60 score={score:.8f}', flush=True)
    report['status'] = 'training_completed'
    report['selected_sha256'] = digest(run / 'best.pt')
    save(run / 'report.json', report)
    data['cache'].close()
    return 0


def evaluate_frozen(run, cfg):
    from configs.data_loader import load_data
    from models.common.long_horizon import evaluate
    from models.surrogates.distillation.trajectory_student import HostTrajectoryForecast, load_student

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    data = load_data(cfg['data_dir'], 'cuda')
    rows = []
    for label, checkpoint in (('full600', run / 'best.pt'), ('legacy127', Path(cfg['legacy_student']))):
        model, scaler, saved = load_student(checkpoint)
        model.requires_grad_(False)
        frozen_sha = digest(checkpoint)
        for split in (('train', 'val', 'test') if label == 'full600' else ('test',)):
            result = evaluate(model, data, scaler, 'cuda', cases(data, split), split=split,
                              predictor=prediction, physical_scoring=True)
            save(run / f'{label}_{split}.json', result)
            for window in ('500-1000', '1000-1500', '1500-2000'):
                value = result['summary'][window]
                rows.append({'model': label, 'split': split, 'cases': result['cases'], 'window_ms': window,
                    'v_nrmse_percent': 100 * value['v_nrmse'], 'ca_nrmse_percent': 100 * value['ca_nrmse'],
                    **{key: value['activation'][key] for key in ('true_events', 'predicted_events', 'matched_events', 'f1')},
                    'checkpoint_sha256': frozen_sha})
        if label == 'full600':
            timings, host = [], None
            for name, sample in cases(data, 'test'):
                path = next(path for path in data['test'] if path.name == name)
                raw = np.array(data['cache'].get(path).fields(sample, 0, 251), copy=True)
                history_cpu = torch.from_numpy(scaler.encode(raw)[None])
                if host is None:
                    started = time.perf_counter()
                    host = HostTrajectoryForecast(model, history_cpu)
                    preparation = time.perf_counter() - started
                with torch.inference_mode():
                    history_gpu = history_cpu.cuda()
                    warm = model(history_gpu)
                    del warm
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    output = model(history_gpu)
                    torch.cuda.synchronize()
                    gpu_seconds = time.perf_counter() - started
                    del output, history_gpu
                    started = time.perf_counter()
                    history_cpu = torch.from_numpy(scaler.encode(raw)[None])
                    output_cpu = host(history_cpu)
                    host_seconds = time.perf_counter() - started
                    del output_cpu
                timings.append({'case': [name, sample], 'gpu_forward_seconds': gpu_seconds,
                                'raw_ram_normalize_to_owned_cpu_seconds': host_seconds})
            save(run / 'timing_test90.json', {'cases': 90, 'host_preparation_seconds': preparation,
                'gpu_forward_mean_seconds': float(np.mean([row['gpu_forward_seconds'] for row in timings])),
                'gpu_forward_p95_seconds': float(np.percentile([row['gpu_forward_seconds'] for row in timings], 95)),
                'gpu_forward_max_seconds': max(row['gpu_forward_seconds'] for row in timings),
                'raw_ram_to_cpu_mean_seconds': float(np.mean([row['raw_ram_normalize_to_owned_cpu_seconds'] for row in timings])),
                'raw_ram_to_cpu_p95_seconds': float(np.percentile([row['raw_ram_normalize_to_owned_cpu_seconds'] for row in timings], 95)),
                'raw_ram_to_cpu_max_seconds': max(row['raw_ram_normalize_to_owned_cpu_seconds'] for row in timings),
                'per_case': timings, 'disk_and_checkpoint_load_excluded': True})
            del host
        del model
        torch.cuda.empty_cache()
    with (run / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = json.loads((run / 'report.json').read_text())
    report.update(status='completed', final_counts={'train': 600, 'val': 60, 'test': 90},
                  selected_file_unchanged=digest(run / 'best.pt') == report['selected_sha256'])
    save(run / 'report.json', report)
    data['cache'].close()
    return 0 if report['selected_file_unchanged'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'train', 'evaluate'), required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        print('Submit project execution through server254 Slurm', flush=True)
        return 2
    cfg = json.loads((args.run / 'registration.json').read_text())
    return {'prepare': prepare, 'train': train, 'evaluate': evaluate_frozen}[args.stage](args.run, cfg)


if __name__ == '__main__':
    sys.exit(main())
