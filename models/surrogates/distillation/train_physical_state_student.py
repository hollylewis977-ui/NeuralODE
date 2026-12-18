# 带物理状态学生的训练入口（主线不调用）。
"""Train a pure NN state model using observed-past targets and physical defects."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from configs.data_loader import BatchCache, Scaler, load_data, normalize_coords, set_seed, sha256
from configs.default_config import OPTION_NAMES, parse_args as training_args
from models.common.graph_ode import coarse_geometry
from models.common.long_horizon import save
from models.common.trainer import field_loss, loss_nodes, perturb_history
from models.physics.crn_physics import (
    CONCENTRATION_FLOOR, CRNPhysics, EPS, exponential_midpoint_defect, micro_map_defect)
from models.AR.ar_ode import ReferenceOperator
from models.Pure_ODE.pure_ode import PureGraphODE
from models.surrogates.distillation.physical_state_student import (
    ARPhysicalStateStudent, JointStateMapStudent, PhysicalStateStudent, load_physical_state_student)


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


def initialize_history_encoder(model, path):
    """Copy only the observation MLP and GRU from a past-only AR checkpoint."""
    checkpoint_sha = sha256(path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    reference = ReferenceOperator(**{key: value for key, value in saved['model_config'].items()
                                     if key != 'model_type'})
    reference.load_state_dict(saved['model_state_dict'], strict=True)
    reference.to(device=model.field_scale.device, dtype=model.field_scale.dtype).eval().requires_grad_(False)
    before = {name: tensor_sha(value) for name, value in model.state_dict().items()}
    model.encoder.observation_encoder.load_state_dict(reference.observation_encoder.state_dict(), strict=True)
    model.encoder.history_cell.load_state_dict(reference.memory_cell.state_dict(), strict=True)
    mapping = {name: 'encoder.' + name.replace('memory_cell.', 'history_cell.', 1)
               for name in reference.state_dict()
               if name.startswith(('observation_encoder.', 'memory_cell.'))}
    student_state, reference_state = model.state_dict(), reference.state_dict()
    source_scaler = Scaler.from_state_dict(saved['normalization'])
    metadata = {'mode': 'past_only_AR_encoder8', 'checkpoint_path': str(Path(path).resolve()),
        'checkpoint_sha256': checkpoint_sha,
        'source_config': saved['model_config'], 'source_normalization': saved['normalization'],
        'source_supervision_end_ms': saved['supervision_end_ms'], 'source_epoch': saved.get('epoch'),
        'source_policy': saved.get('policy', {}), 'source_state_tensor_count': len(reference_state),
        'mapped_tensor_count': len(mapping), 'mapped_tensors': mapping,
        'mapped_tensor_sha256': {name: tensor_sha(reference_state[name]) for name in mapping},
        'reference_implementation': {'path': str(Path(sys.modules[ReferenceOperator.__module__].__file__).resolve()),
            'sha256': sha256(sys.modules[ReferenceOperator.__module__].__file__)},
        'scope': 'Only eight historical-encoder tensors copied; all dynamics/H/q heads remain fresh. '
                 'Checkpoint metadata is checked here; the registered AR run/log lineage audit is separate.',
        'checks': {'strict_reference_load': True, 'reference_ar': saved['model_type'] == ReferenceOperator.model_type,
            'checkpoint_unchanged_during_initialization': sha256(path) == checkpoint_sha,
            'only_8_tensors': len(mapping) == 8,
            'mapped_values_identical': all(torch.equal(reference_state[name], student_state[destination])
                                           for name, destination in mapping.items()),
            'independent_storage': all(reference_state[name].data_ptr() != student_state[destination].data_ptr()
                                       for name, destination in mapping.items()),
            'other_components_fresh_unchanged': all(tensor_sha(value) == before[name]
                for name, value in student_state.items() if name not in mapping.values()),
            'source_supervision_only_to500': saved['supervision_end_ms'] == 500,
            'strict_past_validation': saved.get('policy', {}).get('strict_validation') is True,
            'no_pca': saved.get('pca') is None,
            'same_normalization': (np.array_equal(source_scaler.scale, model.field_scale.detach().cpu().numpy()) and
                                   np.array_equal(source_scaler.minimum, model.field_minimum.detach().cpu().numpy()))}}
    return reference, metadata


@torch.no_grad()
def validate_past(model, data_dir, cases, scaler, device, cache):
    """Predict held-out parts of <=500 ms history, without future-label access."""
    was_training = model.training
    model.eval()
    rows = []
    scale, minimum = scaler.scale.astype(np.float64), scaler.minimum.astype(np.float64)
    denominator = np.array([150., .0012], dtype=np.float64)
    for name, sample in cases:
        physical = cache.get(Path(data_dir) / name).fields(sample, 0, 251)
        history = torch.from_numpy(scaler.encode(physical)[None]).to(device)
        for prefix_ms in (100, 200, 300):
            prefix = prefix_ms // 2 + 1
            steps = 251 - prefix
            prediction = model.rollout(history[:, :prefix], model.coords, model.adjacency, steps)[0].cpu().numpy()
            decoded = prediction.astype(np.float64) * scale + minimum
            target = physical[prefix:].astype(np.float64)
            finite = bool(np.isfinite(decoded).all() and np.isfinite(target).all())
            rmse = np.sqrt(np.mean((decoded - target) ** 2, axis=(0, 1), dtype=np.float64)) if finite else None
            rows.append({'batch': name, 'sample': sample, 'prefix_ms': prefix_ms, 'first_score_ms': prefix_ms + 2,
                'last_score_ms': 500, 'frames': steps, 'nodes': physical.shape[1], 'finite': finite,
                'v_nrmse': float(rmse[0] / denominator[0]) if finite else None,
                'ca_nrmse': float(rmse[1] / denominator[1]) if finite else None,
                'v_rmse_mv': float(rmse[0]) if finite else None,
                'ca_rmse_nm': float(rmse[1] * 1e6) if finite else None})
            del prediction, decoded, target
        del physical, history
    model.train(was_training)
    finite = all(row['finite'] for row in rows)
    return {'cases': len(cases), 'case_prefix_pairs': len(rows), 'finite': finite,
        'summary': {key: float(np.mean([row[key] for row in rows])) if finite else None
                    for key in ('v_nrmse', 'ca_nrmse', 'v_rmse_mv', 'ca_rmse_nm')},
        'per_case': rows,
        'protocol': {'prefix_ms': [100, 200, 300], 'label_end_ms': 500, 'future_truth_read': False,
            'field_requests': [{'batch': name, 'sample': sample, 'start': 0, 'stop': 251} for name, sample in cases],
            'nrmse_denominators_mV_mM': [150., .0012], 'normalization': scaler.state_dict(),
            'aggregation': 'physical F64 space-time RMSE per case/prefix, then equal case/prefix mean',
            'model_input': 'Only the prefix through100/200/300ms; autonomous NN output through500ms',
            'selection': 'Diagnostic only; no magnitude threshold, best selection or future score feedback',
            'implementation': {'path': str(Path(__file__).resolve()), 'sha256': sha256(__file__)}}}


def graph_tensors(path, device):
    with np.load(path, allow_pickle=False) as graph:
        neighbors = np.array(graph['neighbors'], copy=True)
    count, degree = neighbors.shape
    rows = np.repeat(np.arange(count), degree)
    indices = torch.from_numpy(np.stack((rows, neighbors.reshape(-1)))).to(device)
    adjacency = torch.sparse_coo_tensor(indices, torch.full((len(rows),), 1. / degree, device=device),
                                        (count, count)).coalesce()
    diagonal = torch.arange(count, device=device).repeat(2, 1)
    lap_indices = torch.cat((indices, diagonal), dim=1)
    lap_values = torch.cat((torch.full((len(rows),), .08, device=device),
                            torch.full((count,), -.08 * degree, device=device)))
    laplacian = torch.sparse_coo_tensor(lap_indices, lap_values, (count, count)).coalesce()
    return adjacency, laplacian


@torch.no_grad()
def conditional_gate_hull(observed, frames, physics):
    """Three discrete past-driven intervals; no claim of true hidden states."""
    observed = np.asarray(observed, dtype=np.float64)
    gates = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14]
    schemes = []
    admissible = True
    for dt in (2., 1., .5):
        count = int(2 * frames[-1] / dt)
        if dt == 2.:
            driving = observed[:count]
        else:
            times = (np.arange(count) + .5) * dt
            left = (times / 2).astype(int)
            weight = ((times - 2 * left) / 2)[:, None, None]
            driving = (1 - weight) * observed[left] + weight * observed[left + 1]
        infs, taus = [], []
        for start in range(0, count, 64):
            field = torch.from_numpy(driving[start:start + 64])
            state = torch.full((*field.shape[:-1], 21), .5, dtype=torch.float64)
            state[..., 0], state[..., 18] = field[..., 0], field[..., 1]
            for index, value in zip((13, 14, 16, 17, 19, 20), (.2, .3, 12., 130., .8, .9)):
                state[..., index] = value
            _, _, inf, tau = physics._reaction(state, False, return_kinetics=True)
            infs.append(inf[..., gates].numpy())
            taus.append(tau[..., gates].numpy())
        inf, tau = np.concatenate(infs), np.concatenate(taus)
        admissible = bool(admissible and np.isfinite(inf).all() and np.isfinite(tau).all()
                          and (tau + EPS > 0).all() and ((inf >= 0) & (inf <= 1)).all())
        bounds = np.zeros((2, observed.shape[1], 13), dtype=np.float64)
        bounds[1] = 1.
        saved = []
        for index in range(count):
            gamma = np.exp(-dt / (tau[index] + EPS))
            bounds = gamma * bounds + (1 - gamma) * inf[index]
            if (index + 1) * dt / 2 in frames:
                saved.append(bounds.copy())
        schemes.append(np.stack(saved))
    values = np.stack(schemes)
    hull = np.stack((values[:, :, 0].min(0), values[:, :, 1].max(0)), axis=1)
    admissible = bool(admissible and np.isfinite(hull).all() and (hull[:, 0] <= hull[:, 1]).all()
                      and ((hull >= 0) & (hull <= 1)).all())
    return hull, admissible


def gate_prior_objective(model, history, item, scaler, args):
    prefix = item['prefix_ms'] // 2 + 1
    nodes = torch.randperm(history.shape[2], device=history.device)[:args.physics_nodes]
    selected = history[:, :prefix + 1, nodes]
    physical = selected[0].detach().cpu().numpy().astype(np.float64)
    physical = physical * scaler.scale.astype(np.float64) + scaler.minimum.astype(np.float64)
    bounds, admissible = conditional_gate_hull(physical, [prefix - 1, prefix], CRNPhysics().double())
    packed, q = model.initial_state(selected[:, :prefix])
    next_q = model.predict_q(model.field(packed), packed[..., 2:], q, model.step_ms)
    next_field = selected[:, prefix]
    next_local = model.encoder.update_memory(packed[..., 2:], next_field, next_field - selected[:, prefix - 1])
    next_encoded_q = model.q_initial(next_field, next_local)
    gates = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14]
    prediction = torch.stack((q[0, :, gates], next_q[0, :, gates], next_encoded_q[0, :, gates]))
    target = torch.from_numpy(bounds[[0, 1, 1]]).to(prediction)
    loss = (torch.relu(target[:, 0] - prediction).square()
            + torch.relu(prediction - target[:, 1]).square()).mean()
    return loss, {'total_loss': float(loss.detach()), 'phase': 'gate_prior',
        'q13_conditional_hinge': float(loss.detach()), 'q13_bound_width_mean': float((target[:, 1] - target[:, 0]).mean()),
        'q13_outside_fraction': float(((prediction < target[:, 0]) | (prediction > target[:, 1])).float().mean()),
        'prefix_ms': item['prefix_ms'], 'last_label_ms': item['prefix_ms'] + 2,
        'source': 'three observed-path conditional intervals, not true q',
        'losses_finite': bool(torch.isfinite(loss)), 'physics_admissible': admissible,
        'final_state_finite': bool(torch.isfinite(q).all() and torch.isfinite(next_q).all()),
        'input_sha256': {'selected_past': tensor_sha(selected), 'nodes': tensor_sha(nodes),
                        'conditional_bounds': tensor_sha(target)},
        'past_physics_loss': None, 'future_physics_loss': None, 'physics_evaluated': False,
        'physics_scope': 'N/A: past-only conditional gate warmup; no future rollout'}


def load_past_state_targets(path):
    """Read frozen observed-past map targets, never a query hidden-state oracle."""
    path = Path(path)
    report = json.loads(path.read_text(encoding='utf-8'))
    hidden = list(range(1, 18)) + [19, 20]
    targets, records = {}, []
    def all_checks(value):
        return all(all_checks(item) for item in value.values()) if isinstance(value, dict) else value is True
    checks = {'completed': report['status'] == 'completed' and report['passed'],
              'source_quality_checks': all_checks(report['checks']),
              'eight_train_cases': len(report['cases']) == 8,
              'only_past_fields': all(row['stop'] <= 251 for row in report['field_reads'])}
    sources = {str(path.resolve()): sha256(path)}
    for row in report['cases']:
        name, sample = row['case']
        artifact, case_path = Path(row['artifact']['path']), Path(row['case_report']['path'])
        sources[str(artifact)] = row['artifact']['sha256']
        sources[str(case_path)] = row['case_report']['sha256']
        case_report = json.loads(case_path.read_text(encoding='utf-8'))
        with np.load(artifact, allow_pickle=False) as saved:
            nodes = np.array(saved['nodes'], dtype=np.int64, copy=True)
            q = np.array(saved['sampled_state'][..., hidden], dtype=np.float32, copy=True)
            times = np.array(saved['times_ms'], copy=True)
            reset_q = saved['state500_after_visible_reset'][nodes][:, hidden]
        key = f'{name}/s{sample:02d}'
        checks[key] = bool(row['split'] == 'train' and int(name[6:9]) < 20
            and sha256(artifact) == row['artifact']['sha256']
            and sha256(case_path) == row['case_report']['sha256']
            and case_report['status'] == 'completed' and case_report['initialization']['passed']
            and not case_report['query_full_init_read'] and not case_report['query_future_truth_read']
            and np.array_equal(times, np.arange(0, 501, 2))
            and np.array_equal(q[-1], reset_q) and np.isfinite(q).all())
        targets[(name, sample)] = {'nodes': torch.from_numpy(nodes), 'q': torch.from_numpy(q)}
        records.append({'case': [name, sample], 'artifact': row['artifact'],
                        'case_report': row['case_report'], 'teacher_initialization': case_report['initialization'],
                        'teacher_physics_sources': {key: value for key, value in case_report['source_sha256'].items()
                                                   if key.endswith('models/physics/crn_physics.py')}})
    return targets, {'report_path': str(path.resolve()), 'report_sha256': sources[str(path.resolve())],
        'checks': checks, 'sources': sources, 'cases': records, 'data_after': report['data_after'],
        'scope': 'Offline <=500ms fixed .02 map + train52 raw-template prior; auxiliary q19 labels, not true q. '
                 'Teacher68976 and training86d224 have unchanged default RHS/ionic_step by source-text diff; '
                 'training adds defect/diagnostic helpers. No new numerical equivalence proof.',
        'hidden_physical_indices': hidden, 'q_scales': [1.] * 15 + [15., 150., 2., 2.],
        'runtime_solver_or_dictionary': False}


def past21_objective(model, history, target):
    """One observed-GRU pass and an unforced learned q replay through <=500ms."""
    nodes = target['nodes'].to(history.device)
    truth = target['q'].to(history)[None]
    observed = history[:, :truth.shape[1], nodes]
    local = observed.new_zeros(observed.shape[0], observed.shape[2], model.width)
    initial_terms, replay_terms = [], []
    gradient_start = max(0, observed.shape[1] - model.encoder.history_steps) if model.training else 0
    previous = observed[:, 0]
    for index in range(observed.shape[1]):
        field = observed[:, index]
        if index:
            replay = model.predict_q(previous, previous_local, replay, model.step_ms)
        delta = torch.zeros_like(field) if index == 0 else field - previous
        if model.training and index < gradient_start:
            with torch.no_grad():
                local = model.encoder.update_memory(local, field, delta)
            local = local.detach()
        elif model.training and torch.is_grad_enabled():
            local = checkpoint(model.encoder.update_memory, local, field, delta, use_reentrant=False)
        else:
            local = model.encoder.update_memory(local, field, delta)
        initialized = model.q_initial(field, local)
        initial_terms.append(((initialized - truth[:, index]) / model.q_scale).square().mean())
        if index == 0:
            replay = initialized
        else:
            replay_terms.append(((replay - truth[:, index]) / model.q_scale).square().mean())
        previous, previous_local = field, local
    initialization_loss, replay_loss = torch.stack(initial_terms).mean(), torch.stack(replay_terms).mean()
    loss = initialization_loss + replay_loss
    with torch.no_grad():
        feedback = model.q_to_local(replay / model.q_scale).tanh()
    return loss, {'total_loss': float(loss.detach()), 'phase': 'past21_warm',
        'q_initial_loss': float(initialization_loss.detach()), 'q_replay_loss': float(replay_loss.detach()),
        'q_initial_frames': observed.shape[1], 'q_rollout_steps': observed.shape[1] - 1,
        'q_teacher_forcing': False, 'last_label_ms': 2 * (observed.shape[1] - 1),
        'source': 'past-only map auxiliary targets; actual V/Ca and observed GRU drive q, q never reset to teacher',
        'history_gradient_frames': min(observed.shape[1], model.encoder.history_steps) if model.training else 0,
        'feedback_tanh_abs_max': float(feedback.abs().max()),
        'feedback_tanh_abs_gt_099_fraction': float((feedback.abs() > .99).float().mean()),
        'losses_finite': bool(torch.isfinite(loss)), 'physics_admissible': None,
        'final_state_finite': bool(torch.isfinite(replay).all() and torch.isfinite(local).all()),
        'input_sha256': {'observed_past': tensor_sha(observed), 'nodes': tensor_sha(nodes),
                        'q_auxiliary_targets': tensor_sha(truth)},
        'past_physics_loss': None, 'future_physics_loss': None, 'physics_evaluated': False,
        'physics_scope': 'N/A: offline past21 supervision; no new CRN evaluation or future rollout'}


def past_field_gradients(model, loss):
    prefixes = ('q_initial_head.', 'q_path_head.', 'q_to_local.')
    parameters = [(name, value) for name, value in model.named_parameters()
                  if value.requires_grad and name.startswith(prefixes)]
    gradients = torch.autograd.grad(loss, [value for _, value in parameters], retain_graph=True, allow_unused=True)
    result = {}
    for prefix in prefixes:
        values = [grad for (name, _), grad in zip(parameters, gradients) if name.startswith(prefix)]
        active = [grad for grad in values if grad is not None]
        result[prefix[:-1]] = {'norm': sum(float(grad.double().square().sum()) for grad in active) ** .5,
                              'none_count': sum(grad is None for grad in values),
                              'finite': all(bool(torch.isfinite(grad).all()) for grad in active)}
    return result


def interval_defect(model, physics, previous, following, tau, nodes, laplacian, bind_next, discretization):
    left = model.physical_path(previous, tau)
    if bind_next:
        packed, q = following
        field = model.field(packed) * model.field_scale + model.field_minimum
        right = torch.cat((field[..., :1], q[..., :17], field[..., 1:2], q[..., 17:]), -1)
    else:
        right = model.physical_path(previous, tau + .02)
    defect = exponential_midpoint_defect if discretization == 'exponential-midpoint' else micro_map_defect
    return defect(left, right, nodes, laplacian, physics)


def physical_rollout(model, state, steps, anchors, taus, nodes, laplacian, physics, discretization):
    terms, details = [], []
    for index in range(steps):
        previous = state
        state, _ = checkpoint(model.step, previous, use_reentrant=False)
        if index in anchors:
            tau = taus[anchors.index(index)]
            term, parts = checkpoint(interval_defect, model, physics, previous, state, tau, nodes,
                                      laplacian, index == steps - 1, discretization, use_reentrant=False)
            terms.append(term)
            details.append({key: float(value.detach()) for key, value in parts.items() if value.ndim == 0})
    return state, torch.stack(terms).mean(), details


def objective(model, history, item, scaler, options, args, laplacian, physics, end_ms=None, physics_weight=None,
              past_state_target=None, past_state_history=None):
    if item.get('phase') == 'gate_prior':
        return gate_prior_objective(model, history, item, scaler, args)
    if item.get('phase') == 'past21_warm':
        return past21_objective(model, history if past_state_history is None else past_state_history,
                                past_state_target)
    weight = item.get('physics_weight', args.physics_weight) if physics_weight is None else physics_weight
    physics_evaluated = weight != 0.
    prefix = item['prefix_ms'] // 2 + 1
    observed = perturb_history(history[:, :prefix], options.history_noise)
    target = history[:, prefix:]
    past_state = model.initial_state(observed)
    past_steps = target.shape[1]
    past_anchors = [0, past_steps // 2, past_steps - 1]
    past_taus = [float(value) for value in torch.rand(2).mul(1.98)] + [1.98]
    nodes = torch.randperm(history.shape[2], device=history.device)[:args.physics_nodes]
    selected = loss_nodes(target, options.loss_nodes)
    fields, past_terms, past_details = [], [], []
    for index in range(past_steps):
        previous = past_state
        past_state, field = checkpoint(model.step, previous, use_reentrant=False)
        fields.append(field)
        if physics_evaluated and index in past_anchors:
            tau = past_taus[past_anchors.index(index)]
            term, parts = checkpoint(interval_defect, model, physics, previous, past_state, tau, nodes,
                                      laplacian, index == past_steps - 1, args.physics_discretization,
                                      use_reentrant=False)
            past_terms.append(term)
            past_details.append({key: float(value.detach()) for key, value in parts.items() if value.ndim == 0})
    prediction = torch.stack(fields, dim=1)
    past_loss, field_parts = field_loss(prediction, observed, target, model.adjacency, scaler, options,
                                        selected_nodes=selected)
    encoded = model.initial_state(history)
    closure = ((past_state[1] - encoded[1]) / model.q_scale).square().mean()
    future_end = item['physics_end_ms'] if end_ms is None else end_ms
    steps = (future_end - 500) // 2
    future_anchors = np.linspace(0, steps - 1, args.physics_anchors).astype(int).tolist() if steps else []
    future_taus = [float(value) for value in torch.rand(args.physics_anchors - 1).mul(1.98)] + [1.98]
    future_loss = history.new_zeros((), dtype=torch.float64)
    future_details, final = [], encoded
    if physics_evaluated and steps:
        final, future_loss, future_details = physical_rollout(model, encoded, steps, future_anchors,
                                                             future_taus, nodes, laplacian, physics,
                                                             args.physics_discretization)
    past_physics = torch.stack(past_terms).mean() if physics_evaluated else future_loss.new_zeros(())
    regularization = model.regularization()
    loss = (past_loss + weight * (past_physics + future_loss)
            + args.q_closure_weight * closure + options.lipschitz_weight * regularization)
    q_replay_details, field_gradients = None, None
    if past_state_target is not None:
        q_replay_loss, q_replay_details = past21_objective(
            model, history if past_state_history is None else past_state_history, past_state_target)
        loss = loss + .1 * q_replay_loss
        field_gradients = past_field_gradients(model, past_loss)
    details = {'total_loss': float(loss.detach()), 'past_field': field_parts,
               'past_physics_loss': float(past_physics.detach()) if physics_evaluated else None,
               'future_physics_loss': float(future_loss.detach()) if physics_evaluated else None,
               'q_closure_loss': float(closure.detach()), 'encoder_regularization': float(regularization.detach()),
               'past_physics_parts': past_details,
               'future_physics_parts': future_details, 'physics_end_ms': future_end,
               'physics_weight': float(weight), 'physics_evaluated': physics_evaluated,
               'physics_scope': 'sampled defects evaluated' if physics_evaluated else 'N/A: data-only past pretraining; no physical calls',
               'physics_discretization': args.physics_discretization,
               'physics_admissible': (all(bool(row['physics_admissible']) for row in past_details + future_details)
                                      if physics_evaluated and args.physics_discretization == 'exponential-midpoint' else None),
               'past_anchor_steps': past_anchors if physics_evaluated else [],
               'past_taus_ms': past_taus if physics_evaluated else [],
               'future_anchor_steps': future_anchors if physics_evaluated else [],
               'future_taus_ms': future_taus if physics_evaluated else [],
               'input_sha256': {key: tensor_sha(value) for key, value in
                                (('past_0_500', history), ('observed_prefix', observed), ('past_target', target),
                                 ('physics_nodes', nodes), ('field_loss_nodes', selected))},
               'losses_finite': bool(torch.isfinite(torch.stack((loss, past_loss, past_physics, future_loss,
                                                               closure, regularization))).all()),
               'final_state_finite': all(bool(torch.isfinite(value).all()) for value in (*past_state, *final))}
    if q_replay_details is not None:
        details.update(past_state_replay=q_replay_details, past_state_weight=.1,
                       past_field_parameter_gradients=field_gradients)
        details['losses_finite'] = bool(details['losses_finite'] and q_replay_details['losses_finite']
                                        and all(item['finite'] for item in field_gradients.values()))
        details['final_state_finite'] = details['final_state_finite'] and q_replay_details['final_state_finite']
    return loss, details


def load_joint_state_map_pairs(report_path, starts_ms=None):
    """Current-map pre->pre collocation assets, not observation-reset targets."""
    report_path = Path(report_path)
    asset = json.loads(report_path.read_text(encoding='utf-8'))
    pairs, sources = [], {str(report_path.resolve()): sha256(report_path)}
    checks = {'asset_completed': asset['status'] == 'completed' and asset['passed'],
              'eight_cases': len(asset['cases']) == 8}
    for row in asset['cases']:
        path, case_path = Path(row['artifact']['path']), Path(row['case_report']['path'])
        sources[str(path)] = row['artifact']['sha256']
        sources[str(case_path)] = row['case_report']['sha256']
        case_report = json.loads(case_path.read_text(encoding='utf-8'))
        with np.load(path, allow_pickle=False) as saved:
            full = torch.from_numpy(np.array(saved['full_state'], dtype=np.float32, copy=True))
            times = np.array(saved['full_state_times_ms'], copy=True)
        name, sample = row['case']
        checks[f'{name}/s{sample:02d}'] = bool(row['split'] == 'train' and int(name[6:9]) < 20
            and sha256(path) == row['artifact']['sha256']
            and sha256(case_path) == row['case_report']['sha256']
            and case_report['status'] == 'completed' and case_report['initialization']['passed']
            and not case_report['query_full_init_read'] and not case_report['query_future_truth_read']
            and np.array_equal(times, [0, 2, 100, 102, 300, 302, 498, 500])
            and bool(torch.isfinite(full).all()))
        for index in (0, 2, 4, 6):
            if starts_ms is None or int(times[index]) in starts_ms:
                pairs.append({'case': [name, sample], 'start_ms': int(times[index]),
                              'end_ms': int(times[index + 1]), 'left': full[index][None],
                              'right': full[index + 1][None]})
    return pairs, {'checks': checks, 'sources': sources, 'pairs': len(pairs),
        'scope': 'Frozen .02 split-map raw0/train52-prior past pre->pre endpoints; auxiliary not true q. '
                 'No reset+ input substitution;500- to500+ is not an autonomous label.',
        'data_after': asset['data_after']}


def build_joint_state_map(initializer_checkpoint, device='cuda', width=64, graph_layers=2,
                          freeze_initializer=True):
    initializer, scaler, saved = load_physical_state_student(initializer_checkpoint, device)
    model = JointStateMapStudent(initializer, width, graph_layers, freeze_initializer).to(device)
    return model, scaler, {'checkpoint_path': str(Path(initializer_checkpoint).resolve()),
        'checkpoint_sha256': sha256(initializer_checkpoint), 'history_init': saved['history_init'],
        'past_state_targets': saved.get('past_state_targets'),
        'scope': 'Initializer only: observed GRU and q_initial; future full21 NN map is fresh. No future h/H.'}


def joint_state_map_loss(model, left, right, visible_weight=1., q_weight=.1):
    following, _ = model.step(left)
    error = (following - right.detach()) / model.state_scale
    component = error.square().mean((0, 1))
    visible = component[[0, 18]].mean()
    gates = component[1:16].mean()
    concentrations = component[[16, 17, 19, 20]].mean()
    q_loss = .5 * (gates + concentrations)
    loss = visible_weight * visible + q_weight * q_loss
    return loss, {'total_loss': float(loss.detach()), 'visible_mse': float(visible.detach()),
        'gate_mse': float(gates.detach()), 'q_concentration_mse': float(concentrations.detach()),
        'visible_weight': visible_weight, 'q_weight': q_weight,
        'component_mse': component.detach().cpu().tolist(),
        'max_abs_scaled_error': float(error.detach().abs().max()),
        'finite': bool(torch.isfinite(following).all() and torch.isfinite(loss)),
        'positive_concentrations': bool((following[..., 16:] > 0).all()),
        'gate_min_max': [float(following[..., 1:16].detach().min()),
                         float(following[..., 1:16].detach().max())]}


def joint_state_map_phase_masks(left, right):
    """Past-map bins; h*j recovery is a proxy, never DI/ERP ground truth."""
    change = right[..., 0] - left[..., 0]
    up = (change > 1.) | ((left[..., 0] < -20.) & (right[..., 0] >= -20.))
    down = ~up & ((change < -1.) | ((left[..., 0] >= -20.) & (right[..., 0] < -20.)))
    recovery = ~(up | down) & (left[..., 0] < -20.) & (
        right[..., 2] * right[..., 3] - left[..., 2] * left[..., 3] > 1e-4)
    return {'activation': up, 'repolarization': down, 'gate_recovery_proxy': recovery,
            'other': ~(up | down | recovery)}


def joint_state_map_phase_metrics(left, right, following, state_scale):
    with torch.no_grad():
        masks = joint_state_map_phase_masks(left, right)
        result = {}
        for name, mask in masks.items():
            count = int(mask.sum())
            value = {'nodes': count, 'component_mse': None, 'identity_component_mse': None}
            if count:
                error = ((following - right) / state_scale)[mask]
                identity = ((left - right) / state_scale)[mask]
                value.update(component_mse=error.square().mean(0).cpu().tolist(),
                             identity_component_mse=identity.square().mean(0).cpu().tolist())
            result[name] = value
        return result


def joint_state_short_flow_target(state, compiled_phase, *, lap, physics, ionic_step,
                                  start_ms=500.):
    """Caller pins9538 gen66c/CRN689; only training uses its original100 microsteps."""
    targets, records = [], []
    inputs = state.detach().float()
    with torch.no_grad():
        initial_finite = bool(torch.isfinite(inputs).all())
        initial = {'finite': initial_finite,
            'gates_in_0_1': bool(((inputs[..., 1:16] >= 0) & (inputs[..., 1:16] <= 1)).all()),
            'positive_concentrations': bool((inputs[..., 16:] > 0).all()),
            'above_reference_concentration_floor': bool((inputs[..., 16:] > CONCENTRATION_FLOOR).all()),
            'minimum_concentration': float(inputs[..., 16:].min()) if initial_finite else None,
            'gate_min_max': [float(inputs[..., 1:16].min()), float(inputs[..., 1:16].max())]
                            if initial_finite else [None, None]}
    if not (initial['finite'] and initial['gates_in_0_1'] and initial['positive_concentrations']
            and initial['above_reference_concentration_floor']):
        return None, {'status': 'failed_teacher_initial_domain', 'initial_domain': initial,
                      'teacher_invoked': False}
    reference = {'generator_path': compiled_phase.__globals__['__file__'],
                 'physics_path': inspect.getfile(type(physics))}
    reference.update(generator_sha256=sha256(reference['generator_path']),
                     physics_sha256=sha256(reference['physics_path']))
    if (reference['generator_sha256'] != '66c951618c19a02a27885d94c0d4b4ad76cc7733ff07af8dd0ab81b41c6badfa'
            or reference['physics_sha256'] != '68976e3ea1b39295d265106128ac268d928b99fd723e10c2a3b74ee761d12473'):
        return None, {'status': 'failed_teacher_reference_sources', 'reference': reference}
    with torch.no_grad():
        for left in inputs:
            record = {'start_ms': start_ms, 'end_ms': start_ms + 2., 'target_detached': True,
                      'compiled_phase_module': compiled_phase.__module__}
            coefficient = torch.ones(len(left), device=left.device, dtype=torch.float32)
            result = compiled_phase(left, start_ms, start_ms + 2., 'joint_map_training_target',
                lap=lap, ionic_step=ionic_step, coefficient=coefficient, physics=physics, report=record)
            if result is None:
                records.append(record)
                return None, {'status': 'failed_teacher_short_flow', 'records': records}
            target, _, _, stats = result
            record.update(stats)
            records.append(record)
            if not stats['domain_passed']:
                return None, {'status': 'failed_teacher_admissibility', 'records': records}
            targets.append(target.detach())
    return torch.stack(targets), {'status': 'completed', 'records': records,
        'reference': reference, 'initial_domain': initial,
        'contract': 'Original F32 diffusion/clip -> F64 ionicRK4 -> F32 endpoints, .02x100; '
                    'not exponential-midpoint, continuous flow or historical producer certification.'}


def joint_state_visited_loss(model, state, compiled_phase, *, lap, physics, ionic_step,
                             start_ms=500., visible_weight=1., q_weight=.1):
    left = state.detach()
    target, teacher = joint_state_short_flow_target(left, compiled_phase, lap=lap, physics=physics,
                                                   ionic_step=ionic_step, start_ms=start_ms)
    if target is None:
        return None, teacher
    loss, parts = joint_state_map_loss(model, left, target, visible_weight, q_weight)
    return loss, {**parts, 'teacher': teacher, 'visited_state_detached': True,
                  'teacher_gradient': False, 'linear_field_path_used': False}


def collect_joint_state_visits(model, state, anchors, steps=750):
    visited = {}
    with torch.no_grad():
        for index in range(steps):
            if index in anchors:
                visited[index] = state.detach()
            state, _ = model.step(state)
    return state, visited


def joint_state_map_checkpoint(model, scaler, **metadata):
    return {'format_version': model.model_type, 'model_type': model.model_type,
            'model_config': model.config(), 'model_state_dict': model.state_dict(),
            'normalization': scaler.state_dict(), **metadata}


def joint_state_map_objective(model, item, *, pair=None, visited_state=None, reference=None):
    """Plan-driven endpoint loss or detached, on-policy local-map supervision."""
    visible_weight, q_weight = item.get('visible_weight', 1.), item.get('q_weight', .1)
    if item['phase'] == 'map_warm':
        loss, parts = joint_state_map_loss(model, pair['left'], pair['right'], visible_weight, q_weight)
        return loss, {**parts, 'phase': item['phase'], 'teacher': 'past_pre_to_pre',
                      'start_ms': pair['start_ms'], 'end_ms': pair['end_ms']}
    return joint_state_visited_loss(model, visited_state, reference['compiled_phase'],
        lap=reference['lap'], physics=reference['physics'], ionic_step=reference['ionic_step'],
        start_ms=item['start_ms'], visible_weight=visible_weight, q_weight=q_weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--training-plan-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--global-memory', choices=('none', 'multi'), default='multi')
    parser.add_argument('--voltage-update', choices=('linear', 'box'), default='linear')
    parser.add_argument('--physics-discretization', choices=('rk4-split', 'exponential-midpoint'), default='rk4-split')
    parser.add_argument('--seed', type=int, default=20261109)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--physics-weight', type=float, default=1e-4)
    parser.add_argument('--q-closure-weight', type=float, default=.01)
    parser.add_argument('--physics-nodes', type=int, default=128)
    parser.add_argument('--physics-anchors', type=int, default=8)
    parser.add_argument('--history-encoder-checkpoint', type=Path)
    parser.add_argument('--ar-backbone-checkpoint', type=Path)
    parser.add_argument('--past-state-targets-report', type=Path)
    parser.add_argument('--ar-lr', type=float, default=1e-5)
    parser.add_argument('--gate-prior-lr', type=float, default=1e-3)
    parser.add_argument('--calcium-floor', type=float, default=1e-6)
    parser.add_argument('--validation-cases-file', type=Path)
    parser.add_argument('--val-every', type=int, default=64)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        print('Submit through Slurm on server 254', flush=True)
        return 2
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    options = training_args(['--model', 'pure', '--supervision-end-ms', '500'])
    scaler, cache = Scaler(), BatchCache()
    files = sorted(args.data_dir.glob('batch_*.npz'))[:20]
    plan = json.loads(args.training_plan_file.read_text(encoding='utf-8'))
    past_targets, past_targets_meta = (load_past_state_targets(args.past_state_targets_report)
                                       if args.past_state_targets_report else ({}, None))
    run = args.output_dir
    run.mkdir(parents=True, exist_ok=True)
    first = cache.get(files[plan[0]['batch_index']])
    coords_physical = np.array(first.array('x_uni')[plan[0]['sample']], dtype=np.float32, copy=True)
    coords = torch.from_numpy(normalize_coords(coords_physical)).to(device)
    adjacency, laplacian = graph_tensors(args.graph, device)
    set_seed(args.seed)
    reference = None
    history_init = {'mode': 'scratch', 'mapped_tensor_count': 0, 'checks': {}}
    if args.ar_backbone_checkpoint:
        saved_ar = torch.load(args.ar_backbone_checkpoint, map_location='cpu', weights_only=False)
        ar = ReferenceOperator(**{key: value for key, value in saved_ar['model_config'].items() if key != 'model_type'})
        ar.load_state_dict(saved_ar['model_state_dict'], strict=True)
        network_data = load_data(args.data_dir, device, k=7)
        coords, adjacency = network_data['coords'], network_data['adjacency']
        network_data['cache'].close()
        model = ARPhysicalStateStudent(ar, coords, adjacency, args.calcium_floor).to(device).train()
        reference = None
        source_scaler = Scaler.from_state_dict(saved_ar['normalization'])
        history_init = {'mode': 'past_only_AR_all49', 'checkpoint_path': str(args.ar_backbone_checkpoint.resolve()),
            'checkpoint_sha256': sha256(args.ar_backbone_checkpoint), 'source_config': saved_ar['model_config'],
            'source_normalization': saved_ar['normalization'], 'source_policy': saved_ar['policy'],
            'source_supervision_end_ms': saved_ar['supervision_end_ms'], 'mapped_tensor_count': len(ar.state_dict()),
            'network_graph': 'canonical load_data k7; physical residual uses separate generator graph',
            'network_coords_sha256': tensor_sha(coords), 'network_adjacency_sha256': tensor_sha(adjacency),
            'feedback_policy': {'voltage': [0., 1.], 'calcium': [args.calcium_floor, 1.]},
            'checks': {'strict_reference_load': True, 'all49': len(ar.state_dict()) == 49,
                'all49_identical': all(torch.equal(value.cpu(), model.encoder.state_dict()[name].cpu())
                                       for name, value in ar.state_dict().items()),
                'source_supervision_only_to500': saved_ar['supervision_end_ms'] == 500,
                'no_pca': saved_ar.get('pca') is None,
                'strict_past_validation': saved_ar['policy']['strict_validation'] is True,
                'source_feedback_clamp_true': saved_ar['policy']['feedback_clamp'] is True,
                'same_normalization': np.array_equal(source_scaler.scale, scaler.scale)
                                      and np.array_equal(source_scaler.minimum, scaler.minimum)}}
        del saved_ar, ar, network_data
    else:
        geometry = coarse_geometry(coords_physical, adjacency, 12) if args.global_memory != 'none' else None
        encoder = PureGraphODE(len(coords), region_count=len(geometry['counts']) if geometry else 0,
                               width=64, graph_layers=2, history_steps=16, memory_mode=args.global_memory).to(device)
        if geometry is not None:
            encoder.set_geometry(geometry)
        model = PhysicalStateStudent(encoder, coords, adjacency, voltage_update=args.voltage_update).to(device).train()
        if args.history_encoder_checkpoint:
            reference, history_init = initialize_history_encoder(model, args.history_encoder_checkpoint)
    physics = CRNPhysics().to(device).requires_grad_(False)
    if args.ar_backbone_checkpoint:
        encoder_ids = {id(p) for p in model.encoder.parameters()}
        groups = [{'params': list(model.encoder.parameters()), 'lr': args.ar_lr},
                  {'params': [p for p in model.parameters() if id(p) not in encoder_ids], 'lr': args.lr}]
    else:
        groups = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=options.weight_decay)
    root = Path(__file__).resolve().parents[3]
    sources = [Path(__file__).resolve(), *(root / name for name in
        ('configs/data_loader.py', 'configs/default_config.py', 'configs/metrics.py',
         'models/surrogates/distillation/physical_state_student.py', 'models/physics/crn_physics.py',
         'models/Pure_ODE/pure_ode.py', 'models/AR/ar_ode.py', 'models/common/graph_ode.py', 'models/common/integrators.py',
         'models/common/trainer.py', 'models/common/long_horizon.py'))]
    validation_cases = (json.loads(args.validation_cases_file.read_text(encoding='utf-8'))['cases']
                        if args.validation_cases_file else [])
    initialization = ('fresh dynamics/H/q with eight strict <=500ms AR history-encoder tensors; no dictionary '
                      'or future-supervised checkpoint' if args.history_encoder_checkpoint else
                      'scratch, no checkpoint or dictionary')
    if args.ar_backbone_checkpoint:
        initialization = 'complete strict <=500ms AR49 backbone with fresh NN q heads; no future-supervised checkpoint'
    preflight_weight = .01 if plan[0].get('physics_weight') == 0 else args.physics_weight
    report = {'status': 'preparing', 'job_id': os.environ['SLURM_JOB_ID'], 'updates': [],
        'source_sha256': {str(path): sha256(path) for path in sources},
        'plan_sha256': sha256(args.training_plan_file), 'graph_sha256': sha256(args.graph),
        'initial_model_sha256': model_sha(model),
        'history_init': history_init, 'past_validations': [],
        'past_state_targets': past_targets_meta,
        'validation_cases_source': {'path': str(args.validation_cases_file.resolve()),
            'sha256': sha256(args.validation_cases_file)} if args.validation_cases_file else None,
        'validation_data_files': [{'batch': name, 'bytes': (args.data_dir / name).stat().st_size,
            'mtime_ns': (args.data_dir / name).stat().st_mtime_ns} for name in sorted({case[0] for case in validation_cases})],
        'data_files': [{'batch': path.name, 'bytes': path.stat().st_size,
                        'mtime_ns': path.stat().st_mtime_ns} for path in files],
        'protocol': {'initialization': initialization, 'observed_ms': [0, 500],
            'label_supervision_ms': [0, 500], 'future_truth_read': False, 'selection': 'fixed last update',
            'memory_mode': args.global_memory, 'seed': args.seed, 'lr': args.lr,
            'AR_backbone_lr': args.ar_lr if args.ar_backbone_checkpoint else None,
            'gate_prior_lr': args.gate_prior_lr if args.ar_backbone_checkpoint else None,
            'calcium_floor_normalized': args.calcium_floor if args.ar_backbone_checkpoint else None,
            'gate_prior': 'observed-only13gate three-discrete-path hull; squared hinge; no inverse-width weighting; '
                          'F32 encoded observations decoded in F64 to drive conditional rates',
            'voltage_update': args.voltage_update, 'physics_discretization': args.physics_discretization,
            'physics_weight': args.physics_weight, 'q_closure_weight': args.q_closure_weight,
            'per_item_physics_weight': 'plan item overrides CLI; zero skips all physical defect evaluation (N/A)',
            'planned_updates': len(plan), 'preflight_physics_weight': preflight_weight,
            'curriculum': [{'phase': phase, 'updates': sum(item.get('phase', 'legacy') == phase for item in plan),
                'physics_end_ms': sorted({item['physics_end_ms'] for item in plan if item.get('phase', 'legacy') == phase}),
                'physics_weights': sorted({item.get('physics_weight', args.physics_weight) for item in plan
                                           if item.get('phase', 'legacy') == phase})}
                for phase in dict.fromkeys(item.get('phase', 'legacy') for item in plan)],
            'past_validation': {'cases': validation_cases, 'prefix_ms': [100, 200, 300],
                'every_updates': args.val_every, 'only_labels_through_ms': 500,
                'diagnostic_only': True, 'magnitude_stopping_threshold': None, 'select_best': False},
            'physics_nodes': args.physics_nodes, 'future_physics_anchors': args.physics_anchors,
            'micro_map_dt_ms': .02, 'state_detach': False, 'runtime_CRN': False,
            'past_options': {key: getattr(options, key) for key in (*OPTION_NAMES, 'loss_nodes', 'grad_clip', 'weight_decay')}},
        'environment': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(), 'threads': 4,
                        'deterministic': True, 'matmul_precision': 'highest', 'TF32': False}}
    if past_targets_meta is not None:
        past_targets_meta['checks'].update({
            'strict_AR_all49': history_init['mode'] == 'past_only_AR_all49'
                and history_init['checkpoint_sha256'] == '9f39d68870b01e34858f03128789c579c3dd625a6d0ce3b960b668b18fbde048'
                and all(history_init['checks'].values()) and args.history_encoder_checkpoint is None,
            'warm_main_cases_have_targets': all((files[item['batch_index']].name, item['sample']) in past_targets
                for item in plan if item.get('phase') == 'past21_warm'),
            'all_auxiliary_cases_have_targets': all(tuple(item.get('q_replay_case',
                (files[item['batch_index']].name, item['sample']))) in past_targets for item in plan),
            'warm_main_equals_auxiliary': all(tuple(item.get('q_replay_case',
                (files[item['batch_index']].name, item['sample']))) == (files[item['batch_index']].name, item['sample'])
                for item in plan if item.get('phase') == 'past21_warm'),
            'same_training_data_stats': all((args.data_dir / Path(path).name).stat().st_size == value['bytes']
                and (args.data_dir / Path(path).name).stat().st_mtime_ns == value['mtime_ns']
                for path, value in past_targets_meta['data_after'].items())})
        report['protocol']['past_state_auxiliary'] = {
            'warm_phase': 'past21_warm', 'warm_lr': args.gate_prior_lr,
            'warm_trainable': 'q_initial_head and q_path_head only; AR49 and zero q_to_local frozen',
            'joint_weight': .1, 'q_teacher_forcing': False, 'observed_field_end_ms': 500,
            'auxiliary_case': 'plan q_replay_case has its own <=500 history; joint main cases need not have q targets',
            'q_replay': 'One clean observed GRU pass; q initialized by NN at0, then250 NN steps without reset',
            'history_gradient': 'same full-history encoder last history_steps frames; q path never detached',
            'labels': 'offline current-map/train52-template past q19; auxiliary not true hidden states',
            'warm_physics': 'N/A: no defect computation', 'selection': 'fixed last; past-only diagnostic validation'}

    def payload(update):
        return {'format_version': model.model_type, 'model_type': model.model_type,
                'model_config': model.config(), 'model_state_dict': model.state_dict(),
                'normalization': scaler.state_dict(), 'updates': update,
                'optimizer_state_dict': optimizer.state_dict(), 'protocol': report['protocol'],
                'history_init': report['history_init'],
                'past_state_targets': report['past_state_targets'],
                'source_sha256': report['source_sha256'], 'plan_sha256': report['plan_sha256']}

    def history_of(item):
        batch = cache.get(files[item['batch_index']])
        return torch.from_numpy(scaler.encode(batch.fields(item['sample'], 0, 251))[None]).to(device)

    def past_target_of(item):
        case = tuple(item.get('q_replay_case', (files[item['batch_index']].name, item['sample'])))
        return past_targets[case] if past_targets_meta else None

    def past_history_of(item, history):
        case = tuple(item.get('q_replay_case', (files[item['batch_index']].name, item['sample'])))
        if past_targets_meta is None or case == (files[item['batch_index']].name, item['sample']):
            return history
        return torch.from_numpy(scaler.encode(cache.get(args.data_dir / case[0]).fields(case[1], 0, 251))[None]).to(device)

    if args.ar_backbone_checkpoint and not all(history_init['checks'].values()):
        report['status'] = 'failed_full_AR_initialization'
        save(run / 'report.json', report)
        return 1
    if past_targets_meta is not None and not all(past_targets_meta['checks'].values()):
        report['status'] = 'failed_past_state_target_protocol'
        save(run / 'report.json', report)
        return 1
    if reference is not None:
        history = history_of(plan[0])
        model.eval()
        with torch.no_grad():
            reference_local = reference.encode_history(history)
            encoded_state = model.encoder.initial_state(history)
            student_local = encoded_state[:, :model.node_count, 2:]
            history_init['first_case_local500'] = {'batch': files[plan[0]['batch_index']].name,
                'sample': plan[0]['sample'], 'observed_ms': [0, 500], 'input_sha256': tensor_sha(history),
                'reference_local_sha256': tensor_sha(reference_local), 'student_local_sha256': tensor_sha(student_local),
                'max_abs': float((student_local - reference_local).abs().max())}
            history_init['checks']['first_case_local500_elementwise_equal'] = torch.equal(student_local, reference_local)
        model.train()
        del history, reference_local, encoded_state, student_local
        if not all(history_init['checks'].values()):
            report['status'] = 'failed_history_encoder_initialization'
            save(run / 'report.json', report)
            return 1
    del reference
    torch.save(payload(0), run / 'initial.pt')
    save(run / 'report.json', report)
    set_seed(args.seed)
    history = history_of(plan[0])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    preflight_item = ({**plan[0], 'phase': 'dynamics'}
                      if plan[0].get('phase') in ('gate_prior', 'past21_warm') else plan[0])
    loss, details = objective(model, history, preflight_item, scaler, options, args, laplacian, physics,
                              end_ms=2000, physics_weight=preflight_weight,
                              past_state_target=past_target_of(plan[0]), past_state_history=past_history_of(plan[0], history))
    if not details['losses_finite'] or not details['final_state_finite'] or details['physics_admissible'] is False:
        if details['losses_finite']:
            report['failed_objective'] = details
        report.update(status='preflight_inadmissible', failed_checks={key: details[key] for key in
                      ('losses_finite', 'final_state_finite', 'physics_admissible')})
        save(run / 'report.json', report)
        return 1
    report['full_shape_preflight'] = {**details, 'status': 'before_backward', 'optimizer_updates': 0}
    save(run / 'report.json', report)
    loss.backward()
    if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
        report.update(status='preflight_gradient_nonfinite')
        save(run / 'report.json', report)
        return 1
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), options.grad_clip, error_if_nonfinite=True)
    torch.cuda.synchronize()
    report['full_shape_preflight'] = {**details, 'status': 'backward_completed', 'gradient_norm': float(gradient),
        'seconds': time.perf_counter() - started, 'peak_cuda_GB': torch.cuda.max_memory_allocated() / 1e9,
        'optimizer_updates': 0, 'initial_weights_unchanged': model_sha(model) == report['initial_model_sha256']}
    save(run / 'report.json', report)
    if not details['final_state_finite'] or not report['full_shape_preflight']['initial_weights_unchanged']:
        return 1
    optimizer.zero_grad(set_to_none=True)
    del history, loss

    def record_validation(update):
        validation = validate_past(model, args.data_dir, validation_cases, scaler, device, cache)
        validation['update'] = update
        save(run / f'past_val_{update:06d}.json', validation)
        report['past_validations'].append({'update': update, 'summary': validation['summary'],
                                         'finite': validation['finite'], 'case_prefix_pairs': validation['case_prefix_pairs']})
        save(run / 'report.json', report)
        print(f"PAST_VALIDATION {update} {json.dumps(validation['summary'])}", flush=True)

    if validation_cases:
        record_validation(0)
    warm_encoder_sha = model_sha(model.encoder) if past_targets_meta else None
    warm_feedback_sha = tensor_sha(model.q_to_local.weight) if past_targets_meta else None
    for index, item in enumerate(plan):
        set_seed(args.seed + index)
        model.train()
        if args.ar_backbone_checkpoint:
            warming = item.get('phase') in ('gate_prior', 'past21_warm')
            model.encoder.requires_grad_(not warming)
            model.q_to_local.requires_grad_(not warming)
            optimizer.param_groups[1]['lr'] = args.gate_prior_lr if warming else args.lr
        optimizer.zero_grad(set_to_none=True)
        history = history_of(item)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        loss, details = objective(model, history, item, scaler, options, args, laplacian, physics,
                                 past_state_target=past_target_of(item), past_state_history=past_history_of(item, history))
        if not details['losses_finite'] or not details['final_state_finite'] or details['physics_admissible'] is False:
            if details['losses_finite']:
                report['failed_objective'] = details
            report.update(status='training_inadmissible', failed_update=index + 1,
                          failed_checks={key: details[key] for key in
                                         ('losses_finite', 'final_state_finite', 'physics_admissible')})
            save(run / 'report.json', report)
            return 1
        report['current_attempt'] = {'update': index + 1, **item, **details, 'status': 'before_backward'}
        save(run / 'report.json', report)
        loss.backward()
        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
            report.update(status='training_gradient_nonfinite', failed_update=index + 1)
            save(run / 'report.json', report)
            return 1
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), options.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        row = {'update': index + 1, **item, **details, 'gradient_norm': float(gradient),
               'seconds': time.perf_counter() - started, 'peak_cuda_GB': torch.cuda.max_memory_allocated() / 1e9}
        if past_targets_meta is not None:
            row['optimizer_lrs'] = [float(group['lr']) for group in optimizer.param_groups]
        if item.get('phase') == 'past21_warm':
            row['warm_frozen_checks'] = {'AR49_unchanged': model_sha(model.encoder) == warm_encoder_sha,
                'feedback_unchanged': tensor_sha(model.q_to_local.weight) == warm_feedback_sha,
                'feedback_zero': bool((model.q_to_local.weight == 0).all())}
            if not all(row['warm_frozen_checks'].values()):
                report.update(status='training_past_state_warm_changed_backbone', failed_update=index + 1,
                              failed_objective=row)
                save(run / 'report.json', report)
                return 1
        report['updates'].append(row)
        report['status'] = 'training'
        report.pop('current_attempt')
        temporary = run / 'last.tmp'
        torch.save(payload(index + 1), temporary)
        temporary.replace(run / 'last.pt')
        save(run / 'report.json', report)
        physics_text = f"{row['future_physics_loss']:.7g}" if row['physics_evaluated'] else 'N/A'
        past_text = f"{row['past_field']['total']:.7g}" if row.get('past_field') else 'N/A'
        print(f"PHYSICAL_STUDENT {index + 1}/{len(plan)} total={row['total_loss']:.7g} "
              f"past={past_text} physics={physics_text}", flush=True)
        del history, loss
        if validation_cases and ((args.val_every and (index + 1) % args.val_every == 0) or index + 1 == len(plan)):
            record_validation(index + 1)
    restored, _, _ = load_physical_state_student(run / 'last.pt', device)
    checks = {'own_checkpoint_state_identical': model_sha(restored) == model_sha(model),
              'all_planned_updates': len(report['updates']) == len(plan),
              'plan_unchanged': sha256(args.training_plan_file) == report['plan_sha256'],
              'graph_unchanged': sha256(args.graph) == report['graph_sha256'],
              'data_stats_unchanged': report['data_files'] == [{'batch': path.name, 'bytes': path.stat().st_size,
                  'mtime_ns': path.stat().st_mtime_ns} for path in files],
              'sources_unchanged': all(sha256(path) == digest for path, digest in report['source_sha256'].items())}
    if args.history_encoder_checkpoint:
        checks['history_encoder_checkpoint_unchanged'] = sha256(args.history_encoder_checkpoint) == history_init['checkpoint_sha256']
    if args.ar_backbone_checkpoint:
        checks['AR_backbone_checkpoint_unchanged'] = sha256(args.ar_backbone_checkpoint) == history_init['checkpoint_sha256']
    if past_targets_meta is not None:
        checks['past_state_sources_unchanged'] = all(sha256(path) == digest
            for path, digest in past_targets_meta['sources'].items())
    if args.validation_cases_file:
        checks['validation_cases_unchanged'] = sha256(args.validation_cases_file) == report['validation_cases_source']['sha256']
        checks['past_validation_finite'] = all(item['finite'] for item in report['past_validations'])
        checks['validation_data_stats_unchanged'] = report['validation_data_files'] == [
            {'batch': name, 'bytes': (args.data_dir / name).stat().st_size,
             'mtime_ns': (args.data_dir / name).stat().st_mtime_ns} for name in sorted({case[0] for case in validation_cases})]
    report.update(status='completed', checks=checks, final_model_sha256=model_sha(model))
    save(run / 'report.json', report)
    cache.close()
    return 0 if all(checks.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
