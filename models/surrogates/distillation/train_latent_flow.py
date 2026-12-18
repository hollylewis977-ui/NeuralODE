# 隐空间状态流模型的训练入口（主线不调用）。
"""Supervised raw-latent state flow with a frozen history-only H selector.

This is a new learned SSM candidate, not Pure fine-tuning, teacher-future KD,
or the future-unlabeled route. No fixed temporal basis or coefficient shards
are used by its dynamics. Deployment restores one self-contained checkpoint.
"""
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
from torch import nn

from configs.data_loader import BatchCache, Scaler, set_seed
from models.common.trainer import restore_model
from models.surrogates.distillation.trajectory_student import (
    StableLatentFlow, load_latent_flow, restore_residual_initializer)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def module_sha(model):
    result = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu()
        result.update(str((name, value.shape, value.dtype, value.layout)).encode())
        parts = (value.coalesce().indices(), value.coalesce().values()) if value.is_sparse else (value,)
        for part in parts:
            result.update(part.contiguous().numpy().tobytes())
    return result.hexdigest()


def stat(path):
    value = Path(path).stat()
    return {'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns}


class HistorySelector(nn.Module):
    """Reuse the existing selection formula with a three-buffer kernel base."""

    def __init__(self, saved, device):
        super().__init__()
        self.base = nn.Module()
        for name, value in saved['base'].items():
            self.base.register_buffer(name, value.to(device))
        self.encoder = restore_model(saved['encoder_saved'], device)[0].eval().requires_grad_(False)
        self.mix, self.neighbors = saved['policy']['mix'], saved['policy']['neighbors']
        for name in ('encoded_features', 'encoded_scale'):
            self.register_buffer(name, saved['metric'][name].to(device))
        self.raw_pair_scale = saved['metric']['raw_pair_scale']
        self.encoded_pair_scale = saved['metric']['encoded_pair_scale']
        self.encoder_graph = None

    def select(self, history):
        from models.surrogates.kernel.latent_kernel import LatentKernelForecast
        if self.encoder_graph is None:
            if history.device.type == 'cuda':
                LatentKernelForecast.prepare(self, history)
            else:
                self.encoder_graph = self.encoder.initial_state
        return LatentKernelForecast.select(self, history)

    def select_with_features(self, history, exclude_index=None):
        from models.surrogates.kernel.latent_kernel import LatentKernelForecast
        if self.encoder_graph is None:
            if history.device.type == 'cuda':
                LatentKernelForecast.prepare(self, history)
            else:
                self.encoder_graph = self.encoder.initial_state
        return LatentKernelForecast.select_with_features(self, history, exclude_index)


class LatentFlowPredictor(nn.Module):
    """Physical mV/mM outputs; initial state depends on observed history only."""

    def __init__(self, flow, selector, initializer=None):
        super().__init__()
        self.flow, self.selector = flow, selector.eval().requires_grad_(False)
        self.initializer = initializer
        self.node_count = flow.node_count
        if initializer is not None:
            self.flow.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.selector.eval()
        if self.initializer is not None:
            self.flow.eval()
        return self

    def initial_state(self, history):
        if self.initializer is not None:
            indices, weights, raw, encoded = self.selector.select_with_features(history)
            observed500 = history[0, -1] * self.flow.field_scale + self.flow.field_minimum
            state = self.flow.initialize_from_weights(indices.clone(), weights.clone(), observed500)
            return self.apply_initializer(state, raw.clone(), encoded.clone())
        indices, weights = self.selector.select(history)
        observed500 = history[0, -1] * self.flow.field_scale + self.flow.field_minimum
        return self.flow.initialize_from_weights(indices.clone(), weights.clone(), observed500)

    def apply_initializer(self, state, raw, encoded):
        if self.initializer is None:
            return state
        delta = self.initializer(raw, encoded).reshape_as(state[0])
        hidden = (state[0].double() + delta).to(dtype=state[0].dtype)
        return hidden, hidden.clone(), *state[2:]

    def rollout_state(self, state, steps):
        return self.flow.rollout_state(state, steps)

    def forward(self, history, steps=750):
        return self.rollout_state(self.initial_state(history), steps)[1]

    def checkpoint_payload(self, selector_saved):
        saved = self.flow.checkpoint_payload()
        saved['selector'] = selector_saved
        if self.initializer is not None:
            saved['initializer'] = self.initializer.checkpoint_payload()
        return saved


def load_predictor(path, device='cuda'):
    flow, scaler, saved = load_latent_flow(path, device)
    selector = HistorySelector(saved['selector'], device)
    initializer = restore_residual_initializer(saved['initializer'], device) if saved.get('initializer') else None
    return LatentFlowPredictor(flow, selector, initializer).eval(), scaler, saved


def initializer_feature_scale(selector, raw_dim, encoded_dim, reference):
    """Balance the two already-defined distance blocks; encoded_scale is not repeated."""
    raw = ((1. - selector.mix) / (raw_dim * selector.raw_pair_scale)) ** .5
    encoded = (selector.mix / (encoded_dim * selector.encoded_pair_scale)) ** .5
    return torch.cat((reference.new_full((raw_dim,), raw), reference.new_full((encoded_dim,), encoded)))


@torch.no_grad()
def fit_initializer_pca(features, feature_scale, rank=64):
    """Fit whitened PCA from the supplied train-only native-scaled features."""
    scaled = (features * feature_scale).double()
    mean = scaled.mean(0)
    centered = scaled - mean
    count = len(centered)
    values, vectors = torch.linalg.eigh(centered @ centered.T / (count - 1))
    values, vectors = values[-rank:], vectors[:, -rank:]
    components = (centered.T @ vectors) / ((count - 1) * values).sqrt()[None]
    return mean, components / values.sqrt()[None], values


def initializer_coordinate_loss(initializer, raw, encoded, target_delta):
    """The fixed-H quadratic, normalized by trace(H); no hidden Euclidean proxy."""
    prediction = initializer.output_coordinates(raw, encoded).double()
    target = target_delta.double() @ initializer.metric_factor
    average_diagonal = initializer.metric_factor.square().sum() / initializer.metric_factor.shape[0]
    return (prediction - target).square().mean() / average_diagonal


@torch.no_grad()
def fresh_runtime_targets(flow, cached_targets, cached_state, fresh_state):
    """Translate cached span targets by cached-minus-fresh native anchor baselines.

    This is a F64 span identity. It does not identify native F32 decoding with
    exact linear arithmetic and does not read any future field values.
    """
    fixed = flow.metric_ranges.new_tensor([150., .0012], dtype=torch.float64)
    basis = flow.spatial_basis.double() * (flow.metric_ranges.double() / fixed).repeat(flow.node_count)[:, None]
    gram = basis.T @ basis
    cr, co, cc = cached_state[2:]
    fr, fo, fc = fresh_state[2:]
    cd, fd = co - cr, fo - fr
    constant = co.double() - fo.double() - cd.double() + fd.double()
    correction = cc.double() - fc.double()

    def project(value):
        rhs = (value / fixed).flatten(1) @ basis
        return torch.linalg.solve(gram, rhs.T).T

    decay = torch.exp(-flow._offsets(cached_targets.shape[1], None) / flow.correction_tau_ms).double()
    return cached_targets.double() + project(constant)[:, None] + decay[None, :, None] * project(correction)[:, None]


@torch.no_grad()
def validate(model, data_dir, cases, scaler, device, cache):
    was_training = model.training
    model.eval()
    rows, reads = [], []
    fixed = np.array([150., .0012], dtype=np.float64)
    for name, sample in cases:
        batch = cache.get(data_dir / name)
        past = batch.fields(sample, 0, 251)
        reads.append([name, sample, 0, 251])
        history = torch.from_numpy(scaler.encode(past)[None]).to(device)
        started = time.perf_counter()
        state = model.initial_state(history)
        _, fields = model.rollout_state(state, 750)
        prediction = fields[0].cpu().numpy()
        prediction_sha = hashlib.sha256(prediction.tobytes()).hexdigest()
        prediction_seconds = time.perf_counter() - started
        # The prediction is already materialized and fingerprinted before GT.
        truth = batch.fields(sample, 251, 1001)
        reads.append([name, sample, 251, 1001])
        finite = bool(np.isfinite(prediction).all() and np.isfinite(truth).all())
        error = prediction.astype(np.float64) - truth.astype(np.float64)
        rmse = np.sqrt(np.mean(error ** 2, axis=(0, 1))) if finite else None
        rows.append({'batch': name, 'sample': sample, 'finite': finite,
            'v_nrmse': float(rmse[0] / fixed[0]) if finite else None,
            'ca_nrmse': float(rmse[1] / fixed[1]) if finite else None,
            'prediction_sha256': prediction_sha, 'prediction_seconds': prediction_seconds,
            'future_truth_read_after_prediction': True, 'frames': 750, 'nodes': past.shape[1]})
        del past, history, state, fields, prediction, truth, error
    model.train(was_training)
    finite = all(row['finite'] for row in rows)
    summary = {key: float(np.mean([row[key] for row in rows])) if finite else None
               for key in ('v_nrmse', 'ca_nrmse')}
    return {'summary': summary, 'per_case': rows, 'finite': finite, 'field_reads': reads,
        'score': max(summary.values()) if finite else None,
        'protocol': '750 physical F64 frames, all nodes, RMSE/150mV or .0012mM per case, then case equal; no second Scaler decode; val selection only, no test'}


def fixed_spectrum_design(flow, steps):
    """F64 linear design of the learned flow; native F32 needs separate parity."""
    time = torch.arange(1, steps + 1, device=flow.theta.device, dtype=torch.float64)[:, None]
    angle = time * flow.theta.double()
    damping = torch.exp(-time * flow.damping_rates())
    cosine, sine = damping * angle.cos(), damping * angle.sin()
    transition = torch.stack((cosine - 1., -sine, sine, cosine - 1.), -1)
    transition = transition.reshape(steps, flow.pairs, 2, 2)
    readout = flow.readout.double().reshape(flow.rank, flow.pairs, 2)
    design = torch.einsum('ojb,tjba->toja', readout, transition)
    return transition, design.reshape(steps * flow.rank, 2 * flow.pairs)


@torch.no_grad()
def fixed_spectrum_ridge_step(flow, targets, ridge=None, relative_ridge=1e-6, case_batch_size=32):
    """Return one M/W block solve without mutating the model or its spectrum.

    The first call derives both penalties from the original designs. Reuse
    the returned ridge tuple on later calls to keep one fixed objective.
    Targets and fits are F64; callers must check actual native deployment.
    """
    targets = targets.double()
    cases, steps, _ = targets.shape
    transition, design = fixed_spectrum_design(flow, steps)
    original_m, original_w = flow.prototypes.double(), flow.readout.double()
    width = design.shape[1]

    def hidden(prototypes):
        return torch.einsum('tjba,nja->ntjb', transition, prototypes).reshape(-1, width)

    if ridge is None:
        hidden_energy = targets.new_zeros(())
        for start in range(0, cases, case_batch_size):
            hidden_energy += hidden(original_m[start:start + case_batch_size]).square().sum()
        ridge = (float(relative_ridge * design.square().sum() / width),
                 float(relative_ridge * hidden_energy / width))
    lambda_m, lambda_w = ridge

    def objective(prototypes, readout):
        error = targets.new_zeros(())
        for start in range(0, cases, case_batch_size):
            end = start + case_batch_size
            prediction = hidden(prototypes[start:end]) @ readout.T
            error += (prediction - targets[start:end].reshape(-1, flow.rank)).square().sum()
        return float(error + lambda_m * prototypes.square().sum() + lambda_w * readout.square().sum())

    def solve(gram, rhs, penalty):
        regularized = gram + penalty * torch.eye(width, device=gram.device, dtype=gram.dtype)
        factor, info = torch.linalg.cholesky_ex(regularized, check_errors=True)
        answer = torch.cholesky_solve(rhs, factor)
        eigenvalues = torch.linalg.eigvalsh(regularized)
        residual = torch.linalg.vector_norm(regularized @ answer - rhs)
        scale = torch.linalg.vector_norm(regularized) * torch.linalg.vector_norm(answer) + torch.linalg.vector_norm(rhs)
        return answer, {'cholesky_info': int(info),
            'condition_number': float(eigenvalues[-1] / eigenvalues[0]),
            'relative_normal_residual': float(residual / scale),
            'finite': bool(torch.isfinite(answer).all())}

    before = objective(original_m, original_w)
    gram_m = design.T @ design
    rhs_m = design.T @ targets.permute(1, 2, 0).reshape(steps * flow.rank, cases)
    fitted_m, m_diagnostics = solve(gram_m, rhs_m, lambda_m)
    fitted_m = fitted_m.T.reshape(cases, flow.pairs, 2)
    after_m = objective(fitted_m, original_w)
    gram_w = targets.new_zeros(width, width)
    rhs_w = targets.new_zeros(width, flow.rank)
    for start in range(0, cases, case_batch_size):
        end = start + case_batch_size
        values = hidden(fitted_m[start:end])
        gram_w += values.T @ values
        rhs_w += values.T @ targets[start:end].reshape(-1, flow.rank)
    fitted_w, w_diagnostics = solve(gram_w, rhs_w, lambda_w)
    fitted_w = fitted_w.T
    return fitted_m, fitted_w, {'ridge': ridge, 'objective_before': before,
        'objective_after_M': after_m, 'objective_after_W': objective(fitted_m, fitted_w),
        'M_solve': m_diagnostics, 'W_solve': w_diagnostics,
        'fit_arithmetic': 'F64 fixed-spectrum block least squares; not native deployment',
        'model_mutated': False}


@torch.no_grad()
def history_conditioned_ridge_step(flow, targets, mixing, conditional_targets, ridge=None,
                                   relative_ridge=1e-6, self_weight=1., case_batch_size=32):
    """Return conditional/self M/W ridge fits without changing model or data.

    Dense mixing, runtime-anchor-adjusted conditional targets and the shared spectrum
    are fixed. Reuse the first returned ridge tuple for one fixed objective.
    This solves the ideal F64 model; native F32 deployment requires parity.
    """
    targets, conditional_targets = targets.double(), conditional_targets.double()
    mixing = mixing.to(device=targets.device, dtype=torch.float64)
    cases, steps, _ = targets.shape
    transition, design = fixed_spectrum_design(flow, steps)
    original_m, original_w = flow.prototypes.double(), flow.readout.double()
    width, mu = design.shape[1], float(self_weight)
    case_gram = mixing.T @ mixing + mu * torch.eye(cases, device=targets.device, dtype=targets.dtype)
    design_gram = design.T @ design

    def hidden(prototypes):
        return torch.einsum('tjba,nja->ntjb', transition, prototypes).reshape(-1, width)

    def mixed(prototypes):
        return (mixing @ prototypes.reshape(cases, width)).reshape(cases, flow.pairs, 2)

    if ridge is None:
        joint_energy = targets.new_zeros(())
        conditional_m = mixed(original_m)
        for start in range(0, cases, case_batch_size):
            end = start + case_batch_size
            joint_energy += hidden(conditional_m[start:end]).square().sum()
            joint_energy += mu * hidden(original_m[start:end]).square().sum()
        ridge = (float(relative_ridge * case_gram.trace() / cases * design_gram.trace() / width),
                 float(relative_ridge * joint_energy / width))
    lambda_m, lambda_w = ridge

    def objective(prototypes, readout):
        error = targets.new_zeros(())
        conditional_m = mixed(prototypes)
        for start in range(0, cases, case_batch_size):
            end = start + case_batch_size
            conditional = hidden(conditional_m[start:end]) @ readout.T
            onehot = hidden(prototypes[start:end]) @ readout.T
            error += (conditional - conditional_targets[start:end].reshape(-1, flow.rank)).square().sum()
            error += mu * (onehot - targets[start:end].reshape(-1, flow.rank)).square().sum()
        return float(error + lambda_m * prototypes.square().sum() + lambda_w * readout.square().sum())

    before = objective(original_m, original_w)
    rhs_m = mixing.T @ (conditional_targets.reshape(cases, -1) @ design)
    rhs_m += mu * (targets.reshape(cases, -1) @ design)
    case_values, case_vectors = torch.linalg.eigh((case_gram + case_gram.T) / 2.)
    design_values, design_vectors = torch.linalg.eigh((design_gram + design_gram.T) / 2.)
    denominator = case_values[:, None] * design_values[None] + lambda_m
    transformed = case_vectors.T @ rhs_m @ design_vectors
    fitted_flat = case_vectors @ (transformed / denominator) @ design_vectors.T
    normal = case_gram @ fitted_flat @ design_gram + lambda_m * fitted_flat - rhs_m
    scale = (case_values.abs().max() * design_values.abs().max() + abs(lambda_m)) * fitted_flat.norm() + rhs_m.norm()
    m_diagnostics = {'solver': 'symmetric Sylvester eigendecompositions',
        'minimum_case_eigenvalue': float(case_values.min()), 'minimum_design_eigenvalue': float(design_values.min()),
        'minimum_denominator': float(denominator.min()), 'maximum_denominator': float(denominator.max()),
        'denominator_positive': bool((denominator > 0).all()),
        'condition_number': float(denominator.max() / denominator.min()),
        'relative_normal_residual': float(normal.norm() / scale), 'finite': bool(torch.isfinite(fitted_flat).all())}
    fitted_m = fitted_flat.reshape(cases, flow.pairs, 2)
    after_m = objective(fitted_m, original_w)
    conditional_m = mixed(fitted_m)
    gram_w, rhs_w = targets.new_zeros(width, width), targets.new_zeros(width, flow.rank)
    for start in range(0, cases, case_batch_size):
        end = start + case_batch_size
        conditional, onehot = hidden(conditional_m[start:end]), hidden(fitted_m[start:end])
        gram_w += conditional.T @ conditional + mu * (onehot.T @ onehot)
        rhs_w += conditional.T @ conditional_targets[start:end].reshape(-1, flow.rank)
        rhs_w += mu * (onehot.T @ targets[start:end].reshape(-1, flow.rank))
    regularized = gram_w + lambda_w * torch.eye(width, device=targets.device, dtype=targets.dtype)
    factor, info = torch.linalg.cholesky_ex(regularized, check_errors=True)
    fitted_w = torch.cholesky_solve(rhs_w, factor)
    eigenvalues = torch.linalg.eigvalsh(regularized)
    normal_w = regularized @ fitted_w - rhs_w
    scale_w = eigenvalues.abs().max() * fitted_w.norm() + rhs_w.norm()
    w_diagnostics = {'cholesky_info': int(info), 'condition_number': float(eigenvalues[-1] / eigenvalues[0]),
        'relative_normal_residual': float(normal_w.norm() / scale_w), 'finite': bool(torch.isfinite(fitted_w).all())}
    fitted_w = fitted_w.T
    return fitted_m, fitted_w, {'ridge': ridge, 'self_weight': mu, 'objective_before': before,
        'objective_after_M': after_m, 'objective_after_W': objective(fitted_m, fitted_w),
        'M_solve': m_diagnostics, 'W_solve': w_diagnostics,
        'fit_arithmetic': 'F64 shared-spectrum conditional/self block least squares; not native deployment',
        'mixing_fixed': True, 'model_mutated': False}


def coefficient_clock_design(flow, steps):
    """F64 clock differences, in interleaved cosine/sine coefficient order."""
    time = torch.arange(1, steps + 1, device=flow.theta.device, dtype=torch.float64)[:, None]
    angle = time * flow.theta.double()
    damping = torch.exp(-time * flow.damping_rates())
    return torch.stack((damping * angle.cos() - 1., damping * angle.sin()), -1).flatten(1)


@torch.no_grad()
def case_coefficient_ridge_step(flow, targets, mixing, conditional_targets, ridge=None,
                                relative_ridge=1e-6, self_weight=1., spatial_chunk=32,
                                case_batch_size=32):
    """Solve the fixed-spectrum case-coefficient problem without model mutation.

    The data terms use the actual runtime spatial Gram, while the ridge is
    Euclidean in the unwhitened coefficients. Three eigensystems diagonalize
    that normal operator. No eigenvalue clipping or jitter is applied.
    Native F32 assignment and decoding require their own forward checks.
    """
    targets, conditional_targets = targets.double(), conditional_targets.double()
    mixing = mixing.to(device=targets.device, dtype=torch.float64)
    cases, steps, rank = targets.shape
    design = coefficient_clock_design(flow, steps)
    width, mu = design.shape[1], float(self_weight)
    fixed = targets.new_tensor([150., .0012])
    basis = flow.spatial_basis.double() * (flow.metric_ranges.double() / fixed).repeat(flow.node_count)[:, None]
    space_gram = basis.T @ basis
    case_gram = mixing.T @ mixing + mu * torch.eye(cases, device=targets.device, dtype=targets.dtype)
    time_gram = design.T @ design
    if ridge is None:
        ridge = float(relative_ridge * case_gram.trace() / cases * time_gram.trace() / width * space_gram.trace() / rank)
    penalty = float(ridge)
    case_values, case_vectors = torch.linalg.eigh((case_gram + case_gram.T) / 2.)
    time_values, time_vectors = torch.linalg.eigh((time_gram + time_gram.T) / 2.)
    space_values, space_vectors = torch.linalg.eigh((space_gram + space_gram.T) / 2.)
    conditional_rhs = torch.einsum('td,ntk->ndk', design, conditional_targets)
    rhs = (mixing.T @ conditional_rhs.flatten(1)).reshape(cases, width, rank)
    rhs += mu * torch.einsum('td,ntk->ndk', design, targets)
    rhs = rhs @ space_gram
    spectral = targets.new_empty(cases, width, rank)
    minimum, maximum, maximum_abs = float('inf'), -float('inf'), 0.
    for start in range(0, rank, spatial_chunk):
        end = start + spatial_chunk
        transformed = rhs @ space_vectors[:, start:end]
        transformed = torch.einsum('ni,ndk->idk', case_vectors, transformed)
        transformed = torch.einsum('dj,idk->ijk', time_vectors, transformed)
        denominator = case_values[:, None, None] * time_values[None, :, None] * space_values[None, None, start:end] + penalty
        minimum = min(minimum, float(denominator.min()))
        maximum = max(maximum, float(denominator.max()))
        maximum_abs = max(maximum_abs, float(denominator.abs().max()))
        solved = torch.einsum('ni,ijk->njk', case_vectors, transformed / denominator)
        spectral[:, :, start:end] = torch.einsum('dj,njk->ndk', time_vectors, solved)
    fitted = spectral @ space_vectors.T

    def objective(coefficients):
        self_error, conditional_error = targets.new_zeros(()), targets.new_zeros(())
        flat = coefficients.flatten(1)
        for start in range(0, cases, case_batch_size):
            end = start + case_batch_size
            onehot = torch.einsum('td,ndk->ntk', design, coefficients[start:end])
            mixed = (mixing[start:end] @ flat).reshape(-1, width, rank)
            conditional = torch.einsum('td,ndk->ntk', design, mixed)
            own_residual = onehot - targets[start:end]
            mixed_residual = conditional - conditional_targets[start:end]
            self_error += (own_residual @ space_gram * own_residual).sum()
            conditional_error += (mixed_residual @ space_gram * mixed_residual).sum()
        regularizer = penalty * coefficients.square().sum()
        return {'self_data': float(self_error), 'conditional_data': float(conditional_error),
                'ridge': float(regularizer), 'total': float(mu * self_error + conditional_error + regularizer)}

    normal_squared = targets.new_zeros(())
    for start in range(0, cases, case_batch_size):
        end = start + case_batch_size
        action = (case_gram[start:end] @ fitted.flatten(1)).reshape(-1, width, rank)
        action = torch.einsum('de,nek->ndk', time_gram, action) @ space_gram
        normal_squared += (action + penalty * fitted[start:end] - rhs[start:end]).square().sum()
    scale = maximum_abs * fitted.norm() + rhs.norm()
    before, after = objective(flow.coefficients.double()), objective(fitted)
    return fitted, {'ridge': penalty, 'self_weight': mu, 'spatial_chunk': spatial_chunk,
        'case_count': cases, 'steps': steps, 'width': width, 'rank': rank,
        'minimum_case_eigenvalue': float(case_values.min()), 'minimum_time_eigenvalue': float(time_values.min()),
        'minimum_space_eigenvalue': float(space_values.min()), 'minimum_denominator': minimum,
        'maximum_denominator': maximum, 'denominator_positive': minimum > 0.,
        'condition_number': maximum_abs / minimum, 'relative_normal_residual': float(normal_squared.sqrt() / scale),
        'finite': bool(torch.isfinite(fitted).all()), 'objective_before': before['total'], 'objective_after': after['total'],
        'before_parts': before, 'after_parts': after, 'model_mutated': False,
        'fit_arithmetic': 'F64 case/time/actual-space eigensystems; Euclidean coefficient ridge; not native F32 deployment'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-dir', 'projection-report', 'spatial-basis', 'raw-projection', 'case-ids',
                 'bank-metadata', 'encoder-dir', 'validation-cases-file', 'output-dir'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument('--updates', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--pairs', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20261122)
    parser.add_argument('--val-every', type=int, default=128)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        print('Submit through Slurm on server254', flush=True)
        return 2
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    device, run = torch.device('cuda'), args.output_dir
    run.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    set_seed(args.seed)
    root = Path(__file__).resolve().parents[3]
    sources = [Path(__file__).resolve(), *(root / path for path in (
        'configs/data_loader.py', 'configs/default_config.py', 'models/common/trainer.py',
        'models/common/graph_ode.py', 'models/common/integrators.py', 'models/Pure_ODE/pure_ode.py',
        'models/Pure_ODE/acceleration/fast_encoder.py', 'models/surrogates/kernel/latent_kernel.py',
        'models/surrogates/kernel/kernel_model.py', 'models/surrogates/distillation/trajectory_student.py'))]
    inputs = [args.projection_report, args.spatial_basis, args.raw_projection, args.case_ids,
              args.bank_metadata, args.validation_cases_file, args.encoder_dir.parent / 'build_report.json',
              *(args.encoder_dir / name for name in ('encoder.pt', 'metric.pt', 'policy.pt'))]
    if args.source_manifest:
        inputs.append(args.source_manifest)
    pins = {str(path): sha(path) for path in (*sources, *inputs)}
    report = {'status': 'preparing', 'job_id': os.environ['SLURM_JOB_ID'], 'updates': [], 'validations': [],
        'actual_distinct_train_cases': 0,
        'source_inputs': pins, 'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'protocol': {'route': 'Supervised H-selector latent flow; not Pure continuation, not teacher-future KD, not strict-B',
            'labels': '600train actual502-2000 raw projected residuals; only history selects val initial states',
            'observed_ms': [0, 500], 'train_label_ms': [502, 2000], 'future_query_feedback': False,
            'step_ms': 2., 'full_frames': 750, 'latent_loss': 'sum squared latent error/(batch*750*node_count)',
            'target_cast': 'frozen raw projection F64 to F32 for optimization; physical validation uses F64 error',
            'seed': args.seed, 'planned_updates': args.updates, 'batch_size': args.batch_size,
            'persistent_pairs': args.pairs // 4, 'dissipative_pairs': args.pairs - args.pairs // 4,
            'mode_structure': 'fixed before training: undamped rotations plus learned nonnegative damping; not a long-time accuracy guarantee',
            'rotation_arithmetic': 'F64 angle/damping/rotation intermediates; native F32 parameters and decoder',
            'lr': {'prototypes_readout': .001, 'theta': .00001, 'raw_decay': .0001}, 'grad_clip': 1.,
            'selection': 'last and maximum-channel whole-window12val best separately; no test',
            'selector': 'frozen original mix.5/K2, train pair scales, half-cache convention; first call original prepare/select',
            'selector_development_exposure': 'd172 long-supervised H encoder; legacy selector policy used60val future scores; this12val is not newly unseen',
            'reference_anchor': 'bank normalizedF16 ref500 decoded once to physicalF32; differs from raw projection actual500 anchor',
            'query_anchor': 'actual observed500 passed through F32 Scaler encode/decode; roundtrip declared',
            'runtime_CRN': False, 'runtime_parent_or_library': False, 'teacher_future_rollout': False,
            'temporal_Q_in_dynamics': False, 'coefficient_shards_loaded': False, 'test_evaluated': False}, 'checks': {}}
    save(run / 'report.json', report)
    projection = json.loads(args.projection_report.read_text(encoding='utf-8'))
    cases = json.loads(args.case_ids.read_text(encoding='utf-8'))
    bank = torch.load(args.bank_metadata, map_location='cpu', weights_only=False, mmap=True)
    encoder_saved = torch.load(args.encoder_dir / 'encoder.pt', map_location='cpu', weights_only=False)
    metric = torch.load(args.encoder_dir / 'metric.pt', map_location='cpu', weights_only=False)
    policy = torch.load(args.encoder_dir / 'policy.pt', map_location='cpu', weights_only=False)
    selector_build = json.loads((args.encoder_dir.parent / 'build_report.json').read_text(encoding='utf-8'))
    checks = report['checks']
    checks.update(raw600_completed=projection['status'] == 'completed' and projection['passed'] is True
        and projection['complete_cases'] == 600 and projection['raw_latent_usable_for_training'] is True,
        raw_artifact_frozen=all(pins[str(path)] == projection['artifacts'][str(path)]['sha256'] for path in (args.raw_projection, args.case_ids)),
        basis_frozen=pins[str(args.spatial_basis)] == projection['source_inputs'][str(args.spatial_basis)]['sha256'],
        same600_case_order=cases == json.loads(json.dumps(bank['training_cases'])) and len(cases) == len(set(map(tuple, cases))) == 600,
        train_members_only=all(name in {f'batch_{i:03d}.npz' for i in range(20)} for name, _ in cases),
        H_selector_parent=policy['original_ode_reference_sha256'] == 'd17208abbbe89444788c2466926525c0c84a9a1f3b1daa9df1929ef2ae64ad81',
        selector_build_integrity=selector_build['status'] == 'completed' and selector_build['encoder_weights_equal'] is True
            and all(pins[str(args.encoder_dir / item['file'])] == item['sha256'] for item in selector_build['files']),
        registered_selector=policy['mix'] == .5 and policy['neighbors'] == 2,
        same_normalization=bank['normalization'] == encoder_saved['normalization'])
    if args.source_manifest:
        manifest = json.loads(args.source_manifest.read_text(encoding='utf-8'))
        checks['frozen_source_manifest'] = all(sha(path) == digest for path, digest in manifest['source_sha256'].items())
    save(run / 'report.json', report)
    if not all(checks.values()):
        report['status'] = 'failed_inputs'
        save(run / 'report.json', report)
        return 1
    scaler = Scaler.from_state_dict(bank['normalization'])
    selector_saved = {'encoder_saved': encoder_saved, 'metric': metric, 'policy': policy,
        'base': {name: bank['state_dict'][name].clone() for name in ('reference_features', 'frame_indices', 'node_indices')}}
    refs = bank['state_dict']['reference_fields'].float() * torch.from_numpy(scaler.scale) + torch.from_numpy(scaler.minimum)
    basis = torch.from_numpy(np.array(np.load(args.spatial_basis, mmap_mode='r'), dtype=np.float32, copy=True))
    flow = StableLatentFlow(basis, refs, scaler.state_dict(), pairs=args.pairs).to(device).float()
    predictor = LatentFlowPredictor(flow, HistorySelector(selector_saved, device)).train()
    selector_hash = module_sha(predictor.selector)
    raw = np.load(args.raw_projection, mmap_mode='r')
    targets = torch.from_numpy(np.array(raw, dtype=np.float32, copy=True)).to(device)
    del bank, raw, refs, basis
    initialization_started = time.perf_counter()
    with torch.no_grad():
        centered = targets - targets.mean(1, keepdim=True)
        power = torch.fft.rfft(centered, dim=1).abs().square().sum((0, 2))
        power[0] = 0.
        power_cpu = power.cpu().double().numpy()
        initial_rng = np.random.default_rng(args.seed)
        bins = initial_rng.choice(np.arange(1, len(power_cpu)), args.pairs, replace=True,
                                  p=power_cpu[1:] / power_cpu[1:].sum())
        jitter = initial_rng.uniform(-.5, .5, args.pairs)
        theta = 2. * np.pi * (bins + jitter) / 750.
        decay = initial_rng.uniform(-10., -3., args.pairs)
        flow.theta.copy_(torch.as_tensor(theta, device=device, dtype=flow.theta.dtype))
        flow.raw_decay.copy_(torch.as_tensor(decay, device=device, dtype=flow.raw_decay.dtype))
        torch.cuda.synchronize()
    report['dynamics_initialization'] = {'source': 'all600 raw train latent targets, no val/test or temporal Q',
        'seed': args.seed, 'raw_projection_sha256': pins[str(args.raw_projection)],
        'power': 'rFFT of each case/latent after subtracting its time mean; summed over case+latent; DC excluded',
        'pairs': args.pairs, 'sample_rule': 'mode pairs with replacement from power; half-bin uniform jitter; trainable theta',
        'theta_formula': '2*pi*(bin+jitter)/750, per2ms step', 'sampled_bins': bins.tolist(),
        'theta_initial_sha256': hashlib.sha256(flow.theta.detach().cpu().numpy().tobytes()).hexdigest(),
        'theta_initial_minmax': [float(flow.theta.min()), float(flow.theta.max())],
        'raw_decay_initial_minmax': [float(flow.raw_decay.min()), float(flow.raw_decay.max())],
        'raw_decay_rule': 'independent uniform[-10,-3] per pair, trainable',
        'loss_targets_centered': False, 'seconds': time.perf_counter() - initialization_started}
    del centered, power
    optimizer = torch.optim.AdamW([{'params': [flow.prototypes, flow.readout], 'lr': 1e-3},
        {'params': [flow.theta], 'lr': 1e-5}, {'params': [flow.raw_decay], 'lr': 1e-4}])
    report['protocol']['weight_decay'] = optimizer.defaults['weight_decay']
    rng = np.random.default_rng(args.seed)
    stream = np.concatenate([rng.permutation(len(cases)) for _ in range((args.updates * args.batch_size + len(cases) - 1) // len(cases))])
    plan = stream[:args.updates * args.batch_size].reshape(args.updates, args.batch_size).tolist()
    save(run / 'training_plan.json', {'seed': args.seed, 'sampling': 'balanced repeated uniform600 permutations', 'indices': plan})
    report['training_plan_sha256'] = sha(run / 'training_plan.json')
    validation_cases = json.loads(args.validation_cases_file.read_text(encoding='utf-8'))['cases']
    cache = BatchCache(2)
    data_paths = [args.data_dir / name for name in sorted({name for name, _ in cases + validation_cases})]
    before_stats = {str(path): stat(path) for path in data_paths}
    checks['raw_training_dataset_stat_matches_projection'] = all(
        before_stats[str(args.data_dir / name)] == projection['data_guards'][str(args.data_dir / name)]['after']
        for name in sorted({name for name, _ in cases}))
    if not checks['raw_training_dataset_stat_matches_projection']:
        report['status'] = 'failed_training_data_provenance'
        save(run / 'report.json', report)
        return 1

    def payload(update):
        return {**flow.checkpoint_payload(), 'selector': selector_saved, 'updates': update,
            'optimizer_state_dict': optimizer.state_dict(), 'protocol': report['protocol'], 'source_inputs': pins,
            'training_plan_sha256': report['training_plan_sha256']}

    def objective(indices):
        prediction = flow.latent_trajectory(indices, 750)
        return (prediction - targets[indices]).square().sum() / (len(indices) * 750 * flow.node_count)

    torch.save(payload(0), run / 'initial.pt')
    initial_hash = module_sha(flow)
    indices = torch.tensor(plan[0], device=device)
    torch.cuda.reset_peak_memory_stats()
    step_started = time.perf_counter()
    loss = objective(indices)
    finite_loss = bool(torch.isfinite(loss))
    report['preflight'] = {'status': 'before_backward', 'loss': float(loss.detach()) if finite_loss else None, 'optimizer_updates': 0}
    save(run / 'report.json', report)
    if not finite_loss:
        report['status'] = 'failed_preflight_loss'
        save(run / 'report.json', report)
        return 1
    loss.backward()
    gradients_finite = all(bool(torch.isfinite(p.grad).all()) for p in flow.parameters() if p.grad is not None)
    checks['full750_backward_finite'] = bool(torch.isfinite(loss)) and gradients_finite
    if not checks['full750_backward_finite']:
        report['status'] = 'failed_preflight_gradient'
        save(run / 'report.json', report)
        return 1
    gradient = torch.nn.utils.clip_grad_norm_(flow.parameters(), 1., error_if_nonfinite=True)
    torch.cuda.synchronize()
    report['preflight'].update(status='backward_completed', gradient_norm=float(gradient),
        seconds=time.perf_counter() - step_started, peak_cuda_GB=torch.cuda.max_memory_allocated() / 1e9)
    checks['preflight_weights_unchanged'] = module_sha(flow) == initial_hash
    optimizer.zero_grad(set_to_none=True)
    del loss
    name, sample = cases[0]
    past = cache.get(args.data_dir / name).fields(sample, 0, 251)
    history = torch.from_numpy(scaler.encode(past)[None]).to(device)
    restored, _, _ = load_predictor(run / 'initial.pt', device)
    with torch.no_grad():
        initial = predictor.initial_state(history)
        complete, fields = predictor.rollout_state(initial, 20)
        middle, first = predictor.rollout_state(initial, 10)
        final, second = predictor.rollout_state(middle, 10)
        restored_final, restored_fields = restored.rollout_state(restored.initial_state(history), 20)
        normalized_difference = (torch.cat((first, second), 1) - fields) / flow.field_scale
        checks['standalone_reload'] = all(torch.equal(a, b) for a, b in zip(complete, restored_final)) and torch.equal(fields, restored_fields)
        checks['complete_state_continuation'] = all(torch.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(complete, final))
        checks['field_continuation'] = bool((normalized_difference.abs() <= 1e-5).all())
        report['preflight']['continuation_normalized_max'] = float(normalized_difference.abs().max())
        report['preflight']['continuation_normalized_rms'] = float(normalized_difference.double().square().mean().sqrt())
        report['preflight']['continuation_state_max'] = [float((a - b).abs().max()) for a, b in zip(complete, final)]
        report['preflight']['continuation_scope'] = 'First actual train history only:20steps versus10+10; F32 tolerances, not whole1500ms or accuracy certification'
    del restored, initial, complete, fields, middle, first, final, second, restored_final, restored_fields, history, past
    if not all(checks.values()):
        report['status'] = 'failed_preflight'
        save(run / 'report.json', report)
        return 1
    best_score = float('inf')

    def record_validation(update):
        nonlocal best_score
        result = validate(predictor, args.data_dir, validation_cases, scaler, device, cache)
        save(run / f'validation_{update:06d}.json', result)
        report['validations'].append({'update': update, 'summary': result['summary'], 'finite': result['finite']})
        if result['finite'] and result['score'] < best_score:
            best_score = result['score']
            torch.save(payload(update), run / 'val_best.pt')
            report['selected'] = {'update': update, 'score': best_score}
        save(run / 'report.json', report)

    record_validation(0)
    seen_indices = set()
    for index, batch in enumerate(plan):
        predictor.train()
        optimizer.zero_grad(set_to_none=True)
        indices = torch.tensor(batch, device=device)
        torch.cuda.reset_peak_memory_stats()
        step_started = time.perf_counter()
        loss = objective(indices)
        loss.backward()
        finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all()) for p in flow.parameters() if p.grad is not None)
        if not finite:
            report.update(status='failed_training_gradient', attempted_update=index + 1)
            save(run / 'report.json', report)
            return 1
        gradient = torch.nn.utils.clip_grad_norm_(flow.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        row = {'update': index + 1, 'loss': float(loss.detach()), 'gradient_norm': float(gradient),
            'seconds': time.perf_counter() - step_started, 'peak_cuda_GB': torch.cuda.max_memory_allocated() / 1e9}
        report['updates'].append(row)
        seen_indices.update(batch)
        report['actual_distinct_train_cases'] = len(seen_indices)
        report['status'] = 'training'
        if (index + 1) % args.val_every == 0 or index + 1 == args.updates:
            temporary = run / 'last.tmp'
            torch.save(payload(index + 1), temporary)
            temporary.replace(run / 'last.pt')
            report['last_checkpoint_update'] = index + 1
            record_validation(index + 1)
        save(run / 'report.json', report)
        print('LATENT_FLOW', index + 1, row['loss'], row['seconds'], flush=True)
        del loss
    restored_flow, restored_scaler, restored_saved = load_latent_flow(run / 'last.pt', device)
    checks.update(own_final_flow_reload=module_sha(restored_flow) == module_sha(flow),
        own_final_update=restored_saved['updates'] == args.updates,
        own_final_source_plan=restored_saved['training_plan_sha256'] == report['training_plan_sha256'] == sha(run / 'training_plan.json'),
        own_final_normalization=restored_saved['normalization'] == restored_scaler.state_dict() == scaler.state_dict(),
        all600_train_cases_seen=len(seen_indices) == len(cases) == 600,
        selector_unchanged=module_sha(predictor.selector) == selector_hash,
        selector_no_gradients=all(value.grad is None for value in predictor.selector.parameters()),
        complete_updates=len(report['updates']) == args.updates,
        sources_inputs_unchanged=all(sha(path) == value for path, value in pins.items()),
        data_stats_unchanged=all(stat(path) == before_stats[str(path)] for path in data_paths),
        validation_finite=all(value['finite'] for value in report['validations']))
    checks['runtime_no_CRN_import'] = not any(name == 'models.physics' or name.startswith('models.physics.') for name in sys.modules)
    report.update(status='completed' if all(checks.values()) else 'failed_final_checks',
        final_flow_sha256=module_sha(flow), seconds_total=time.perf_counter() - started,
        environment={'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(), 'TF32': False, 'threads': 4})
    save(run / 'report.json', report)
    cache.close()
    return 0 if all(checks.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
