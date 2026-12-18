# 教师/学生训练入口：先训教师，再把教师蒸馏成学生，最后评估和计时。
"""Distill autonomous Pure ODE teachers into a resumable neural macro-step student."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from configs.data_loader import Scaler, load_data, set_seed, sha256
from configs.default_config import parse_args as training_args
from models.common.long_horizon import batch_tensors, evaluate, save
from models.common.trainer import field_loss, perturb_history, restore_model
from models.physics.crn_physics import (CRNPhysics, PhysicalStateReadout, anchor_loss, ionic_anchor,
                                        load_physical_graph, physical_terms)
from models.surrogates.distillation.stateful_student import StatefulStudent, load_stateful_student

PRIMARY_WINDOWS = ((500, 1000), (1000, 1500), (1500, 2000))


def complete_cases(data, split):
    return [(path.name, sample) for path in data[split]
            for sample in range(data['cache'].get(path).shape[0])]


def observed_case(data, scaler, device, split, case):
    name, sample = case
    path = next(path for path in data[split] if path.name == name)
    fields = data['cache'].get(path).fields(sample, 0, 251)
    return torch.from_numpy(scaler.encode(fields)[None]).to(device)


def complete_rollout(model, history, data, steps=750, gradients=False):
    state, fields, boundaries = model.initial_state(history), [], []
    if isinstance(model, StatefulStudent):
        for offset in range(0, steps, 250):
            count = min(250, steps - offset)
            state, block = model.rollout_state(state, count // 5, gradients)
            fields.append(block)
            boundaries.append(state)
    else:
        def block(current, count):
            output = []
            for _ in range(count):
                current = model.advance(current, data['coords'], data['adjacency'], 2.)
                output.append(model.field(current))
            return current, torch.stack(output, 1)

        for offset in range(0, steps, 10):
            count = min(10, steps - offset)
            state, output = (checkpoint(block, state, count, use_reentrant=False)
                             if gradients else block(state, count))
            fields.append(output)
            if (offset + count) % 250 == 0 or offset + count == steps:
                boundaries.append(state)
    return torch.cat(fields, 1), boundaries


def memory_distillation(states, references, teacher):
    local, regional = [], []
    for state, reference in zip(states, references):
        reference = reference.to(state)
        actual_h, target_h = state[:, :teacher.node_count, 2:], reference[:, :teacher.node_count, 2:]
        local.append((actual_h - target_h).square().mean() / (target_h.square().mean().detach() + 1.))
        if teacher.memory_mode != 'none':
            actual_H, target_H = teacher.global_state(state), teacher.global_state(reference)
            regional.append((actual_H - target_H).square().mean() / (target_H.square().mean().detach() + 1.))
    return torch.stack(local).mean() + (torch.stack(regional).mean() if regional else local[0].new_zeros(()))


def functional_memory_distillation(states, references, target, teacher, data, delays=(10, 50, 100)):
    """Probe student memory with frozen teacher dynamics at the same visible field."""
    losses = []
    for boundary, (state, reference) in enumerate(zip(states[:-1], references[:-1]), 1):
        visible = teacher.field(reference).detach()
        probe = teacher.pack(torch.cat((visible, state[:, :teacher.node_count, 2:]), -1),
                             teacher.global_state(state))
        previous = 0
        for delay in delays:
            for offset in range(previous, delay, 10):
                duration = min(10, delay - offset)
                probe = (checkpoint(teacher.advance, probe, data['coords'], data['adjacency'],
                                    duration, None, use_reentrant=False)
                         if torch.is_grad_enabled() else
                         teacher.advance(probe, data['coords'], data['adjacency'], duration))
            reference_field = target[:, boundary * 250 + delay // 2 - 1].detach()
            losses.append((teacher.field(probe) - reference_field).square().mean())
            previous = delay
    return torch.stack(losses).mean()


def tensor_sha(value):
    value = value.detach().cpu()
    digest = hashlib.sha256(str((value.shape, value.dtype, value.layout)).encode())
    parts = (value.coalesce().indices(), value.coalesce().values()) if value.is_sparse else (value,)
    for part in parts:
        digest.update(part.contiguous().numpy().tobytes())
    return digest.hexdigest()


def model_sha(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor_sha(value).encode())
    return digest.hexdigest()


def save_checkpoint(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def validate(model, stage, epoch, args, data, scaler, device, cases):
    model.eval()
    if args.route == 'supervised':
        result = evaluate(model, data, scaler, device, cases['val'], physical_scoring=True)
        score = max(result['summary']['1500-2000'][key] for key in ('v_nrmse', 'ca_nrmse'))
    else:
        rows = []
        with torch.no_grad():
            for name, sample in cases['val']:
                path = next(path for path in data['val'] if path.name == name)
                observed, truth = batch_tensors(data, scaler, device, path, sample, 1000)
                prediction, _ = complete_rollout(model, observed, data, 250)
                error = (prediction.double() - truth.double()).square().mean((0, 1, 2)).sqrt()
                rows.append({'case': [name, sample], 'V': float(error[0]), 'Ca': float(error[1])})
        score = max(float(np.mean([item[key] for item in rows])) for key in ('V', 'Ca'))
        result = {'cases': len(rows), 'per_case': rows, 'selection_score': score,
                  'observed_ms': [0, 500], 'scored_ms': [502, 1000], 'truth_after_1000ms_read': False}
    save(args.output_dir / f'{stage}_val_epoch{epoch:03d}.json', result)
    return score


def initial_teacher(saved, device):
    teacher, _ = restore_model(saved, device)
    teacher.rhs_checkpoint = False
    teacher.checkpoint_interval = 10
    return teacher


def initial_report(args, teacher, cases, saved):
    route = args.route
    label_end_ms = 2000 if route == 'supervised' else 1000
    report = {'status': 'initializing_student' if args.student_only else 'training_teacher',
        'job_id': os.environ['SLURM_JOB_ID'],
        'route': route, 'memory_mode': teacher.memory_mode, 'seed': args.seed,
        'cohort': {'cases': cases, 'counts': {key: len(value) for key, value in cases.items()}},
        'parent_checkpoint': str(args.checkpoint), 'parent_sha256': sha256(args.checkpoint),
        'parent_use': 'completed_frozen_branch_teacher' if args.student_only else 'weights_and_config',
        'protocol': {'observed_ms': [0, 500], 'primary_windows_ms': PRIMARY_WINDOWS,
            'target_window_ms': [1502, 2000], 'target_nrmse': .07 if route == 'supervised' else .10,
            'denominators': {'V_mV': 150., 'Ca_nM': 1200.},
            'aggregation': 'per-case all-node window RMSE / fixed range, then equal case mean',
            'future_truth_in_prediction': False,
            'training_label_end_ms': label_end_ms, 'selection_label_end_ms': label_end_ms,
            'unsupervised_definition': 'parent, training and selection read truth up to 1000ms only; 1002-2000ms truth is read after all weights are frozen',
            'unsupervised_auxiliary': 'declared train-only initial-state dictionary and CRN residual during offline training',
            'deployment': 'neural V/Ca/h/H only; no CRN or ionic integration',
            'teacher_epochs': args.teacher_epochs, 'student_epochs': args.student_epochs,
            'physics_warmup_epochs': args.physics_warmup_epochs if route == 'unsupervised' else 0,
            'student_loss': 'GT up to training_label_end_ms plus frozen teacher fields',
            'state_KD': 'local h and regional H at each500ms boundary',
            'student_teacher_weight': args.distillation_weight, 'student_state_weight': args.state_weight,
            'student_only': args.student_only,
            'functional_distillation': {'weight': args.functional_weight,
                'state_times_ms': [1000, 1500], 'delays_ms': args.functional_delays_ms,
                'visible_condition': 'detached_teacher_field_same_for_both_memories',
                'reference': 'frozen_teacher_autonomous_fields_not_GT',
                'student_rollout_teacher_feedback': False,
                'teacher_parameter_gradients': False, 'student_memory_input_gradients': True},
            'teacher_lr': args.teacher_lr, 'student_lr': args.lr},
        'source_sha256': {str(path): sha256(path) for path in (Path(__file__).resolve(),
            Path(__file__).resolve().parents[3] / 'models/surrogates/distillation/stateful_student.py',
            Path(__file__).resolve().parents[3] / 'models/Pure_ODE/pure_ode.py',
            Path(__file__).resolve().parents[3] / 'models/common/long_horizon.py',
            Path(__file__).resolve().parents[3] / 'models/physics/crn_physics.py')},
        'environment': {'torch': torch.__version__, 'numpy': np.__version__,
                        'gpu': torch.cuda.get_device_name(), 'threads': torch.get_num_threads()},
        'teacher_training': [], 'student_training': []}
    if args.student_only:
        report['teacher_source'] = {'checkpoint': str(args.checkpoint.resolve()),
            'sha256': sha256(args.checkpoint), 'training_protocol': saved.get('full_experiment'),
            'run_report': str(args.checkpoint.parent / 'report.json'),
            'run_report_sha256': sha256(args.checkpoint.parent / 'report.json')}
    if route == 'unsupervised' and not args.student_only:
        report['physics_inputs'] = {'dictionary_path': str(args.dictionary), 'dictionary_sha256': sha256(args.dictionary),
                                   'graph_path': str(args.graph), 'graph_sha256': sha256(args.graph)}
    return report


def train_teacher(teacher, args, data, scaler, device, options, cases, saved, report, rng):
    run, route = args.output_dir, args.route
    dictionary = head = physics = nodes = None
    if route == 'unsupervised':
        with np.load(args.dictionary) as stored:
            dictionary = {key: stored[key] for key in stored.files}
        head = PhysicalStateReadout(teacher, dictionary['full_state'])
        physics = CRNPhysics().to(device)
        data['physical_laplacian'] = load_physical_graph(args.graph, device)
        nodes = torch.linspace(0, data['nodes'] - 1, args.physics_nodes, device=device).long()
    groups = [{'params': teacher.parameters(), 'lr': args.teacher_lr}]
    if head is not None:
        groups.append({'params': head.parameters(), 'lr': args.head_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=options.weight_decay)

    def save_teacher(path, epoch):
        value = {**saved, 'model_config': teacher.config(), 'model_state_dict': teacher.state_dict(),
                 'initialization': {'kind': report['parent_use'], 'route': route},
                 'full_experiment': report['protocol'], 'epoch': epoch,
                 'supervision_end_ms': 2000 if route == 'supervised' else 1000,
                 'policy': {**saved.get('policy', {}), 'strict_validation': route == 'unsupervised'}}
        value.pop('optimizer_state_dict', None)
        value.pop('scheduler_state_dict', None)
        if head is not None:
            value['physics_head_state_dict'] = head.state_dict()
        value['source_sha256'] = report['source_sha256']
        value['optimizer_state_dict'] = optimizer.state_dict()
        save_checkpoint(path, value)

    best_score = float('inf')
    for epoch in range(1, args.teacher_epochs + 1):
        order = rng.permutation(len(cases['train'])).tolist()
        save(run / f'teacher_plan_epoch{epoch:03d}.json', [cases['train'][index] for index in order])
        completed = []
        for number, index in enumerate(order, 1):
            set_seed(args.seed + epoch * len(order) + number)
            started = time.perf_counter()
            case = cases['train'][index]
            teacher.train()
            optimizer.zero_grad(set_to_none=True)
            path = next(path for path in data['train'] if path.name == case[0])
            if route == 'supervised':
                observed, truth = batch_tensors(data, scaler, device, path, case[1])
                predicted, _ = complete_rollout(teacher, perturb_history(observed, options.history_noise), data, gradients=True)
                loss, _ = field_loss(predicted, observed, truth, data['adjacency'], scaler, options)
                loss = loss + (predicted[:, 500:] - truth[:, 500:]).square().mean()
            else:
                physics_on = epoch > args.physics_warmup_epochs
                observed, truth = batch_tensors(data, scaler, device, path, case[1], 1000)
                predicted, states = complete_rollout(teacher, perturb_history(observed, options.history_noise), data,
                                                     750 if physics_on else 250, gradients=True)
                loss, _ = field_loss(predicted[:, :250], observed, truth, data['adjacency'], scaler, options)
                reference = ionic_anchor(dictionary, observed, scaler)
                initial = anchor_loss(teacher, head, observed, reference, nodes)
                loss = loss + args.anchor_weight * initial
                if physics_on:
                    terms = [physical_terms(teacher, head, physics, state, data, nodes) for state in states]
                    residual = torch.stack([item[0] for item in terms]).mean()
                    domain = torch.stack([item[1] for item in terms]).mean()
                    loss = loss + args.physics_weight * residual + domain
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(teacher.parameters(), options.grad_clip, error_if_nonfinite=True)
            if head is not None:
                torch.nn.utils.clip_grad_norm_(head.parameters(), options.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            completed.append(case)
            row = {'epoch': epoch, 'case_number': number, 'case': case, 'loss': float(loss.detach()),
                   'gradient_norm': float(norm), 'seconds': time.perf_counter() - started}
            save(run / 'progress.json', {'stage': 'teacher', **row, 'cases_per_epoch': len(order)})
            print('FULL_TEACHER', json.dumps(row), flush=True)
            if number % 30 == 0:
                save_teacher(run / 'teacher_last.pt', epoch)
            del loss, observed, predicted, truth
            if route == 'unsupervised':
                del initial, reference, states
                if physics_on:
                    del terms, residual, domain
        score = validate(teacher, 'teacher', epoch, args, data, scaler, device, cases)
        save_teacher(run / 'teacher_last.pt', epoch)
        if score < best_score:
            best_score = score
            save_teacher(run / 'teacher_best.pt', epoch)
        report['teacher_training'].append({'epoch': epoch, 'completed_cases': completed,
            'unique_cases': len(set(map(tuple, completed))), 'validation_cases': len(cases['val']), 'selection_score': score})
        save(run / 'report.json', report)


def train_student(teacher, args, data, scaler, device, options, cases, report, rng):
    run, route = args.output_dir, args.route
    set_seed(args.seed)
    student = StatefulStudent(teacher, data['coords'], data['adjacency'], args.freeze_encoder).to(device)
    optimizer = torch.optim.AdamW((p for p in student.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=options.weight_decay)
    report.update(status='training_student', selected_teacher_sha256=sha256(run / 'teacher_best.pt'),
                  initial_student_state_sha256=model_sha(student))
    save(run / 'report.json', report)

    def save_student(path, epoch):
        value = {'format_version': 'stateful_student_v1', 'model_type': student.model_type,
                 'model_config': student.config(), 'model_state_dict': student.state_dict(),
                 'normalization': scaler.state_dict(), 'protocol': report['protocol'],
                 'teacher_sha256': sha256(run / 'teacher_best.pt'), 'epoch': epoch,
                 'source_sha256': report['source_sha256'], 'optimizer_state_dict': optimizer.state_dict()}
        save_checkpoint(path, value)

    best_score = float('inf')
    for epoch in range(1, args.student_epochs + 1):
        order = rng.permutation(len(cases['train'])).tolist()
        save(run / f'student_plan_epoch{epoch:03d}.json', [cases['train'][index] for index in order])
        completed = []
        for number, index in enumerate(order, 1):
            set_seed(args.seed + 100000 + epoch * len(order) + number)
            started = time.perf_counter()
            case = cases['train'][index]
            observed = observed_case(data, scaler, device, 'train', case)
            with torch.no_grad():
                target, references = complete_rollout(teacher, observed, data)
            student.train()
            optimizer.zero_grad(set_to_none=True)
            predicted, states = complete_rollout(student, perturb_history(observed, options.history_noise), data, gradients=True)
            kd = (predicted - target).square().mean()
            state_kd = memory_distillation(states, references, teacher)
            functional_kd = (functional_memory_distillation(states, references, target, teacher, data,
                                                          args.functional_delays_ms)
                             if args.functional_weight else predicted.new_zeros(()))
            path = next(path for path in data['train'] if path.name == case[0])
            if route == 'supervised':
                _, truth = batch_tensors(data, scaler, device, path, case[1])
                supervised, _ = field_loss(predicted, observed, truth, data['adjacency'], scaler, options)
                loss = supervised + (predicted[:, 500:] - truth[:, 500:]).square().mean() + args.distillation_weight * kd
            else:
                _, truth = batch_tensors(data, scaler, device, path, case[1], 1000)
                supervised, _ = field_loss(predicted[:, :250], observed, truth, data['adjacency'], scaler, options)
                loss = supervised + kd
            del truth
            loss = loss + args.state_weight * state_kd + args.functional_weight * functional_kd
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(student.parameters(), options.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            completed.append(case)
            row = {'epoch': epoch, 'case_number': number, 'case': case, 'loss': float(loss.detach()),
                   'field_KD': float(kd.detach()), 'memory_KD': float(state_kd.detach()),
                   'functional_KD': float(functional_kd.detach()),
                   'gradient_norm': float(norm), 'seconds': time.perf_counter() - started}
            save(run / 'progress.json', {'stage': 'student', **row, 'cases_per_epoch': len(order)})
            print('FULL_STUDENT', json.dumps(row), flush=True)
            if number % 30 == 0:
                save_student(run / 'student_last.pt', epoch)
            del loss, kd, state_kd, functional_kd, observed, predicted, states, references, target, supervised
        score = validate(student, 'student', epoch, args, data, scaler, device, cases)
        save_student(run / 'student_last.pt', epoch)
        if score < best_score:
            best_score = score
            save_student(run / 'student_best.pt', epoch)
        report['student_training'].append({'epoch': epoch, 'completed_cases': completed,
            'unique_cases': len(set(map(tuple, completed))), 'validation_cases': len(cases['val']), 'selection_score': score})
        save(run / 'report.json', report)


def continuation_check(student, data, scaler, device, cases):
    with torch.no_grad():
        initial = student.initial_state(observed_case(data, scaler, device, 'test', cases['test'][0]))
        continuous, fields = student.rollout_state(initial.clone(), 200)
        state, blocks = initial.clone(), []
        for _ in range(4):
            state, block = student.rollout_state(state, 50)
            blocks.append(block)
    return {'end_ms': 2500, 'input_end_ms': 500, 'fields_bitwise_equal': torch.equal(fields, torch.cat(blocks, 1)),
        'state_bitwise_equal': torch.equal(continuous, state), 'fields_finite': bool(torch.isfinite(fields).all()),
        'beyond2000_truth_accuracy_assessed': False,
        '2002_2500_V_min_mV': float(fields[:, 750:, :, 0].min()) * 150. - 100.,
        '2002_2500_V_max_mV': float(fields[:, 750:, :, 0].max()) * 150. - 100.,
        '2002_2500_Ca_min_mM': float(fields[:, 750:, :, 1].min()) * .0012,
        '2002_2500_Ca_max_mM': float(fields[:, 750:, :, 1].max()) * .0012}


def rollout_timing(model, data, scaler, device, cases):
    rows = []
    model.eval()
    with torch.no_grad():
        for name, sample in cases['test']:
            path = next(path for path in data['test'] if path.name == name)
            raw = data['cache'].get(path).fields(sample, 0, 251)
            elapsed = []
            for repetition in range(4):
                torch.cuda.synchronize()
                started = time.perf_counter()
                history = torch.from_numpy(scaler.encode(raw)[None]).to(device)
                output = model.rollout(history, data['coords'], data['adjacency'], 750)
                physical = scaler.decode(output[0].cpu().numpy()).copy()
                torch.cuda.synchronize()
                if repetition:
                    elapsed.append(time.perf_counter() - started)
                del history, output, physical
            rows.append({'case': [name, sample], 'seconds': elapsed})
    return {'cases': len(rows), 'rows': rows,
        'mean_seconds': float(np.mean([value for row in rows for value in row['seconds']])),
        'input': 'raw CPU RAM251frames', 'output': 'owned CPU physical F32750frames43573nodesV_Ca',
        'includes': ['normalization', 'H2D', 'fresh history encoding', '750frame rollout', 'D2H', 'physical decoding', 'owned output copy'],
        'excludes': ['disk IO', 'checkpoint loading', 'one warmup per case']}


def evaluate_frozen(teacher, student, args, data, scaler, device, cases, report):
    run = args.output_dir
    report.update(status='frozen_full_evaluation', selected_student_sha256=sha256(run / 'student_best.pt'),
                  future_truth_unsealed_after_all_training=True, evaluation={})
    save(run / 'report.json', report)
    evaluated_models = (('student', student),) if args.student_only else (('teacher', teacher), ('student', student))
    for stage, model in evaluated_models:
        report['evaluation'][stage] = {}
        for split in ('train', 'val', 'test'):
            result = evaluate(model, data, scaler, device, cases[split], split=split, physical_scoring=True)
            save(run / f'{stage}_{split}_all.json', result)
            report['evaluation'][stage][split] = {'cases': result['cases'], 'summary': result['summary']}
            save(run / 'report.json', report)
    report['continuation'] = continuation_check(student, data, scaler, device, cases)
    report['timing'] = {}
    for stage, model in evaluated_models:
        report['timing'][stage] = rollout_timing(model, data, scaler, device, cases)
        save(run / 'report.json', report)
    teacher_checks = {'teacher_file_unchanged': sha256(run / 'teacher_best.pt') == report['selected_teacher_sha256'],
        'teacher_eval_and_frozen': not teacher.training and all(not p.requires_grad and p.grad is None
                                                               for p in teacher.parameters())}
    report.update(status='completed', teacher_checks=teacher_checks, target_passed=all(
        report['evaluation']['student']['test']['summary']['1500-2000'][key] <= report['protocol']['target_nrmse']
        for key in ('v_nrmse', 'ca_nrmse')))
    save(run / 'report.json', report)
    return all(teacher_checks.values())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--student-only', action='store_true')
    parser.add_argument('--functional-weight', type=float, default=0.)
    parser.add_argument('--functional-delays-ms', type=int, nargs='+', default=[10, 50, 100])
    parser.add_argument('--route', choices=('supervised', 'unsupervised'), default='supervised')
    parser.add_argument('--teacher-epochs', type=int, default=3)
    parser.add_argument('--student-epochs', type=int, default=10)
    parser.add_argument('--teacher-lr', type=float, default=1e-5)
    parser.add_argument('--physics-warmup-epochs', type=int, default=1)
    parser.add_argument('--dictionary', type=Path)
    parser.add_argument('--graph', type=Path)
    parser.add_argument('--physics-nodes', type=int, default=128)
    parser.add_argument('--physics-weight', type=float, default=.001)
    parser.add_argument('--anchor-weight', type=float, default=.01)
    parser.add_argument('--head-lr', type=float, default=1e-3)
    parser.add_argument('--state-weight', type=float, default=.01)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--seed', type=int, default=20261108)
    parser.add_argument('--distillation-weight', type=float, default=0.)
    parser.add_argument('--freeze-encoder', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        print('Submit through Slurm on server 254', flush=True)
        return 2
    if args.student_only:
        args.teacher_epochs = 0
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    set_seed(args.seed)
    run = args.output_dir
    run.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data_dir, device)
    cases = {split: complete_cases(data, split) for split in ('train', 'val', 'test')}
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    scaler = Scaler.from_state_dict(saved['normalization'])
    options = training_args(['--model', 'pure'])
    for key, value in saved['training_options'].items():
        setattr(options, key, value)
    options.event_loss = 'split'
    teacher = initial_teacher(saved, device)
    if args.student_only:
        (run / 'teacher_best.pt').symlink_to(args.checkpoint.resolve())
    report = initial_report(args, teacher, cases, saved)
    save(run / 'report.json', report)
    save(run / 'cohort.json', report['cohort'])
    rng = np.random.default_rng(args.seed)

    if not args.student_only:
        train_teacher(teacher, args, data, scaler, device, options, cases, saved, report, rng)
    del teacher
    torch.cuda.empty_cache()
    teacher_saved = torch.load(run / 'teacher_best.pt', map_location='cpu', weights_only=False)
    teacher, _ = restore_model(teacher_saved, device)
    teacher.eval().requires_grad_(False)

    train_student(teacher, args, data, scaler, device, options, cases, report, rng)
    torch.cuda.empty_cache()
    student, _, _ = load_stateful_student(run / 'student_best.pt', device)

    passed = evaluate_frozen(teacher, student, args, data, scaler, device, cases, report)
    data['cache'].close()
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
