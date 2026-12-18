"""Controlled geometry and hidden-state reparameterization for frozen Pure ODEs.

This module does not add physical diffusion or identify ionic states.  With a zero
adapter, ``fixed64_delta64`` is a change of coordinates of ``old_h_dynamic``:
effective_h = event_h + delta, delta(event) = 0, delta' = old_h'.
Prepare/rebase at an event using a state predicted from the permitted history.
"""

from __future__ import annotations

import copy
import math
import types
from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch import nn


def annulus_mask(raw_coords, edge_index, *, center=(40., 40.), radius_mm=12.,
                 width_mm=2.5, gap_degrees=0., gap_center_degrees=0.):
    """Return lesion nodes and retained original edges for an analytic annulus.

    Coordinates are physical mm. ``edge_index`` is [2,E], in original order.
    A positive gap is centered at ``gap_center_degrees`` measured from +x.
    Both damaged endpoints and any intersection of the complete edge segment
    with the lesion remove an edge. No nearest-neighbor graph is rebuilt.
    """
    xy = np.asarray(raw_coords, dtype=np.float64)
    edges = (edge_index.detach().cpu().numpy() if torch.is_tensor(edge_index)
             else np.asarray(edge_index))
    inner, outer = radius_mm - width_mm / 2, radius_mm + width_mm / 2
    half_gap, gap_center = np.deg2rad(gap_degrees / 2), np.deg2rad(gap_center_degrees)
    points = xy - np.asarray(center, dtype=np.float64)

    def damaged(value):
        radii = np.linalg.norm(value, axis=-1)
        radial = (radii >= inner - 1e-10) & (radii <= outer + 1e-10)
        if gap_degrees == 0:
            return radial
        angles = np.arctan2(value[..., 1], value[..., 0]) - gap_center
        angles = np.arctan2(np.sin(angles), np.cos(angles))
        return radial & (np.abs(angles) >= half_gap - 1e-12)

    node_mask = damaged(points)
    rows, cols = edges
    a, d = points[rows], points[cols] - points[rows]
    aa, ab = np.sum(d * d, axis=1), np.sum(a * d, axis=1)
    candidates = [np.zeros(len(rows)), np.ones(len(rows))]
    for radius in (inner, outer):
        discriminant = ab * ab - aa * (np.sum(a * a, axis=1) - radius * radius)
        root = np.sqrt(np.maximum(discriminant, 0.))
        for sign in (-1, 1):
            t = np.full(len(rows), np.nan)
            np.divide(-ab + sign * root, aa, out=t,
                      where=(discriminant >= -1e-10) & (aa > 0))
            candidates.append(np.where((t >= 0) & (t <= 1), t, 0.))
    if gap_degrees:
        for angle in (gap_center - half_gap, gap_center + half_gap):
            ray = np.array([np.cos(angle), np.sin(angle)])
            denominator = d[:, 0] * ray[1] - d[:, 1] * ray[0]
            numerator = -(a[:, 0] * ray[1] - a[:, 1] * ray[0])
            t = np.full(len(rows), np.nan)
            np.divide(numerator, denominator, out=t, where=np.abs(denominator) > 1e-14)
            candidates.append(np.where((t >= 0) & (t <= 1), t, 0.))
    parameters = np.sort(np.stack(candidates, axis=1), axis=1)
    parameters = np.concatenate((parameters,
                                 (parameters[:, :-1] + parameters[:, 1:]) / 2), axis=1)
    # Circle and gap-ray intersections partition each segment into intervals
    # with constant lesion membership. Endpoints also retain tangency checks.
    intersection = damaged(a[:, None] + parameters[:, :, None] * d[:, None]).any(axis=1)
    keep = ~node_mask[rows] & ~node_mask[cols] & ~intersection
    return {'node_mask': node_mask, 'edge_keep': keep,
            'segment_intersection': intersection,
            'spec': {'kind': 'annulus', 'center': list(center), 'radius_mm': radius_mm,
                     'width_mm': width_mm, 'gap_degrees': gap_degrees,
                     'gap_center_degrees': gap_center_degrees}}


@dataclass
class ControlledState:
    """``h`` is delta in fixed64_delta64, and the actual h in the other modes.

    ``time_ms`` is elapsed time after rebasing, never an observed future field.
    The event baseline ``base_h`` is held constant through all RK stages.
    """

    field: torch.Tensor
    h: torch.Tensor
    memory: torch.Tensor
    base_h: torch.Tensor | None = None
    mode: str = 'fixed64_delta64'
    time_ms: float = 0.

    def detach(self):
        return ControlledState(self.field.detach(), self.h.detach(), self.memory.detach(),
                               None if self.base_h is None else self.base_h.detach(),
                               self.mode, self.time_ms)


@dataclass
class ControlledDerivative:
    field: torch.Tensor
    h: torch.Tensor
    memory: torch.Tensor


class ConditionedDeltaAdapter(nn.Module):
    """Small hidden-only residual, initially exactly zero, bounded by 0.05/ms.

    Inputs: field2, effective h64, lifted H24 (zero channels without H), fixed
    normalized position2, and four control features. Parameters may be shared
    by assigning the same adapter instance to multiple controlled wrappers.
    """

    def __init__(self, hidden_width=64, memory_dim=24, residual_scale=0.05):
        super().__init__()
        self.hidden_width = int(hidden_width)
        self.memory_dim = int(memory_dim)
        self.residual_scale = float(residual_scale)
        input_width = 2 + hidden_width + memory_dim + 2 + 4
        self.net = nn.Sequential(nn.Linear(input_width, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(),
                                 nn.Linear(64, hidden_width))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, field, effective_h, lifted_H, positions, control_features):
        features = torch.cat((field, effective_h, lifted_H, positions, control_features), dim=-1)
        return self.residual_scale * self.net(features).tanh()


def _masked_pool(model, value):
    pooled = value.new_zeros(value.shape[0], model.region_count, value.shape[-1])
    return pooled.index_add(1, model.control_active_labels,
                            value[:, model.control_active_indices]) / model.counts[None, :, None]


def _coarse_counts(raw_coords, rows, cols, labels, count):
    # Reuse the project's existing PV-hole test, including its precise boundary
    # convention, to match the original coarse_geometry/10002 construction.
    from configs.data_loader import _blocked_by_holes
    centers = np.array(((40, 40), (80, 40), (40, 80), (80, 80)), dtype=np.float64)
    valid = ~_blocked_by_holes(raw_coords[rows], raw_coords[cols], centers, 7.)
    weights = np.zeros((count, count), dtype=np.float32)
    np.add.at(weights, (labels[rows[valid]], labels[cols[valid]]), 1.)
    weights = (weights + weights.T) / 2
    np.fill_diagonal(weights, 0.)
    degree = weights.sum(1)
    return np.diag(degree) - weights, max(float(degree.max()), 1.), valid


class ControlledPureODE(nn.Module):
    """Frozen model copy with controlled fine graph, H geometry, and h modes.

    Inactive-node field/h values are held at their event values at every stage;
    these are excluded from fine edges and regional pooling, and are not called
    dead-cell equilibrium values. Only ``adapter`` parameters can be trained.
    """

    def __init__(self, base_model, graph, active_mask, parent_region,
                 normalized_coords, control_features, metadata):
        super().__init__()
        self.base_model = base_model.eval().requires_grad_(False)
        if hasattr(self.base_model, 'rhs_checkpoint'):
            self.base_model.rhs_checkpoint = False
        self.adapter = None
        self.register_buffer('graph', graph)
        self.register_buffer('active_mask', active_mask)
        self.register_buffer('parent_region', parent_region)
        self.register_buffer('coords', normalized_coords)
        self.register_buffer('control_features', control_features)
        self.metadata = metadata
        self.control_present = bool(metadata['removed_edges'] or metadata['lesion_nodes'])
        self.node_count = base_model.node_count
        self.width = base_model.width

    @property
    def region_index(self):
        return getattr(self.base_model, 'region_index', None)

    def train(self, mode=True):
        super().train(mode)
        self.base_model.eval()
        return self

    def rebase(self, state, mode='fixed64_delta64'):
        """Split predicted event h, and lift each old H to its surviving child."""
        field = self.base_model.field(state).clone()
        old_h = state[:, :self.node_count, 2:2 + self.width].clone()
        if self.base_model.memory_mode != 'none':
            old_H = state[:, self.node_count:, :self.base_model.memory_dim]
            memory = old_H[:, self.parent_region].clone()
        else:
            memory = state.new_zeros(state.shape[0], 0, self.base_model.memory_dim)
        if mode == 'fixed64_delta64':
            return ControlledState(field, torch.zeros_like(old_h), memory, old_h, mode)
        return ControlledState(field, old_h, memory, None, mode)

    def effective_h(self, state):
        return state.h + state.base_h if state.mode == 'fixed64_delta64' else state.h

    def field(self, state):
        return state.field

    def conserve_neighbor_mass(self, uncut_graph, mode):
        """Redistribute the message weight lost to a lesion, on surviving nodes only."""
        graph = self.graph.coalesce()
        uncut = uncut_graph.coalesce()
        rows = graph.indices()[0]
        row_ids = rows.cpu().numpy()
        values = graph.values().cpu().numpy().astype(np.float64)
        original = np.bincount(uncut.indices()[0].cpu().numpy(), uncut.values().cpu().numpy(),
                               minlength=self.node_count)
        remaining = np.bincount(row_ids, values, minlength=self.node_count)
        live = self.active_mask.cpu().numpy()
        missing = np.where(live, np.maximum(original - remaining, 0.), 0.)
        if mode == 'rescale':
            factor = np.divide(original, remaining, out=np.ones_like(original), where=remaining > 0.)
            values *= factor[row_ids]
            diagonal = np.flatnonzero((missing > 0.) & (remaining == 0.))
        elif mode == 'reflect':
            diagonal = np.flatnonzero(missing > 0.)
        else:
            return
        extra = torch.as_tensor(diagonal, dtype=rows.dtype, device=rows.device)
        indices = torch.cat((graph.indices(), torch.stack((extra, extra))), dim=1)
        weights = torch.as_tensor(np.concatenate((values, missing[diagonal])),
                                  device=rows.device, dtype=graph.dtype)
        self.graph = torch.sparse_coo_tensor(indices, weights, graph.shape).coalesce()
        self.metadata['boundary_messages'] = mode
        self.metadata['boundary_message_rows'] = int(np.count_nonzero(missing))

    def to_base_state(self, state):
        return self.base_model.pack(torch.cat((state.field, self.effective_h(state)), dim=-1), state.memory)

    def rhs(self, state):
        effective = self.effective_h(state)
        packed = self.base_model.pack(torch.cat((state.field, effective), dim=-1), state.memory)
        # Both canonical and frozen PureGraphODE implement this tensor interface.
        derivative = self.base_model._rhs(packed, self.coords, self.graph)
        field_rate = derivative[:, :self.node_count, :2]
        hidden_rate = derivative[:, :self.node_count, 2:2 + self.width]
        H_rate = self.base_model.global_state(derivative)
        if self.adapter is not None and self.control_present and state.mode == 'fixed64_delta64':
            if self.base_model.memory_mode == 'none':
                lifted = state.field.new_zeros(state.field.shape[0], self.node_count, 0)
            else:
                lifted = state.memory[:, self.base_model.region_index]
            positions = self.coords[None].expand(state.field.shape[0], -1, -1)
            controls = self.control_features[None].expand(state.field.shape[0], -1, -1)
            clock = controls.new_full((*controls.shape[:-1], 1), state.time_ms / 1000.)
            controls = torch.cat((controls, clock), dim=-1)
            hidden_rate = hidden_rate + self.adapter(state.field, effective, lifted, positions, controls)
        live = self.active_mask[None, :, None]
        field_rate = torch.where(live, field_rate, torch.zeros_like(field_rate))
        if state.mode == 'h_frozen':
            hidden_rate = torch.zeros_like(hidden_rate)
        else:
            hidden_rate = torch.where(live, hidden_rate, torch.zeros_like(hidden_rate))
        return ControlledDerivative(field_rate, hidden_rate, H_rate)

    @staticmethod
    def _stage(state, rate, dt):
        return ControlledState(state.field + dt * rate.field, state.h + dt * rate.h,
                               state.memory + dt * rate.memory, state.base_h,
                               state.mode, state.time_ms + dt)

    def advance(self, state, duration_ms, step_ms=None):
        duration = float(duration_ms)
        step = self.base_model.step_ms if step_ms is None else float(step_ms)
        if duration == 0:
            return state
        steps = max(1, math.ceil(duration / step))
        dt = duration / steps
        for _ in range(steps):
            first = self.rhs(state)
            if self.base_model.solver == 'rk4':
                second = self.rhs(self._stage(state, first, dt / 2))
                third = self.rhs(self._stage(state, second, dt / 2))
                fourth = self.rhs(self._stage(state, third, dt))
                values = [value + dt * (a + 2*b + 2*c + d) / 6
                          for value, a, b, c, d in zip(
                              (state.field, state.h, state.memory),
                              (first.field, first.h, first.memory),
                              (second.field, second.h, second.memory),
                              (third.field, third.h, third.memory),
                              (fourth.field, fourth.h, fourth.memory))]
            else:
                second = self.rhs(self._stage(state, first, dt))
                values = [value + (dt / 2) * (a + b) for value, a, b in zip(
                    (state.field, state.h, state.memory),
                    (first.field, first.h, first.memory),
                    (second.field, second.h, second.memory))]
            state = ControlledState(*values, state.base_h, state.mode, state.time_ms + dt)
        return state


def prepare_control(model, raw_coords, adjacency, maskspec=None, *, normalized_coords=None):
    """Copy a Pure ODE and prepare a single fixed event mask without changing it.

    ``maskspec`` is None/{kind:'empty'}, annulus keyword arguments (kind optional),
    or explicit {node_mask:[N]bool, edge_keep:[E]bool}. Graph indices must be in
    coalesced order. ``normalized_coords`` should be the same fixed input used
    before the event; otherwise the existing loader's float32 formula is used.
    Returned attributes include graph, active_mask, parent_region and metadata.
    """
    raw = np.asarray(raw_coords, dtype=np.float64)
    graph = adjacency.coalesce()
    edges = graph.indices().detach().cpu().numpy()
    rows, cols = edges
    spec = {} if maskspec is None else dict(maskspec)
    if 'node_mask' in spec or 'edge_keep' in spec:
        lesion = np.asarray(spec.get('node_mask', np.zeros(len(raw), bool)), dtype=bool)
        keep = np.asarray(spec.get('edge_keep', np.ones(len(rows), bool)), dtype=bool)
        kind = 'explicit'
    elif not spec or spec.get('kind') == 'empty':
        lesion, keep, kind = np.zeros(len(raw), bool), np.ones(len(rows), bool), 'empty'
    else:
        args = {k: v for k, v in spec.items() if k != 'kind'}
        generated = annulus_mask(raw, edges, **args)
        lesion, keep, kind = generated['node_mask'], generated['edge_keep'], 'annulus'
    keep = keep & ~lesion[rows] & ~lesion[cols]
    active = ~lesion
    copied = copy.deepcopy(model).eval().requires_grad_(False)
    parameter = next(copied.parameters())
    device, dtype = parameter.device, parameter.dtype
    retained = torch.sparse_coo_tensor(graph.indices()[:, torch.from_numpy(keep).to(graph.device)],
        graph.values()[torch.from_numpy(keep).to(graph.device)], graph.shape).coalesce().to(device=device, dtype=dtype)
    old_regions = int(model.region_count)
    parent = np.arange(old_regions, dtype=np.int64)
    reference_scale = None
    changed = bool(lesion.any() or not keep.all())
    if model.memory_mode != 'none':
        labels_old = model.region_index.detach().cpu().numpy()
        _, reference_scale, valid = _coarse_counts(raw, rows, cols, labels_old, old_regions)
        if changed:
            active_indices = np.flatnonzero(active)
            inverse = np.full(len(raw), -1, dtype=np.int64)
            inverse[active_indices] = np.arange(len(active_indices))
            same = keep & valid & (labels_old[rows] == labels_old[cols])
            subgraph = coo_matrix((np.ones(int(same.sum())),
                                  (inverse[rows[same]], inverse[cols[same]])),
                                 shape=(len(active_indices), len(active_indices))).tocsr()
            count, labels = connected_components(subgraph, directed=False)
            parent = np.zeros(count, dtype=np.int64)
            parent[labels] = labels_old[active_indices]
            full_labels = np.zeros(len(raw), dtype=np.int64)
            full_labels[active_indices] = labels
            counts = np.bincount(labels, minlength=count).astype(np.float32)
            low, span = raw.min(0), np.maximum(np.ptp(raw, axis=0), 1e-12)
            positions = 2 * (raw - low) / span - 1
            centers = np.zeros((count, 2), dtype=np.float64)
            np.add.at(centers, labels, positions[active_indices])
            centers /= counts[:, None]
            laplacian, _, _ = _coarse_counts(raw, rows[keep], cols[keep], full_labels, count)
            copied.region_count = count
            copied.region_index = torch.as_tensor(full_labels, dtype=torch.long, device=device)
            copied.counts = torch.as_tensor(counts, dtype=dtype, device=device)
            copied.region_coords = torch.as_tensor(centers.astype(np.float32), dtype=dtype, device=device)
            copied.laplacian = torch.as_tensor(laplacian / reference_scale, dtype=dtype, device=device)
            copied.register_buffer('control_active_indices', torch.as_tensor(active_indices, device=device))
            copied.register_buffer('control_active_labels', torch.as_tensor(labels, device=device))
            copied.pool = types.MethodType(_masked_pool, copied)
    if normalized_coords is None:
        raw32 = raw.astype(np.float32)
        normalized_coords = (2 * (raw32 - raw32.min(0)) /
                             (raw32.max(0) - raw32.min(0) + 1e-8) - 1).astype(np.float32)
    positions = torch.as_tensor(normalized_coords, dtype=dtype, device=device)
    values = graph.values().detach().cpu().numpy()
    original_mass = np.bincount(rows, weights=values, minlength=len(raw))
    retained_mass = np.bincount(rows[keep], weights=values[keep], minlength=len(raw))
    retention = np.divide(retained_mass, original_mass, out=np.ones(len(raw)), where=original_mass != 0)
    distance = cKDTree(raw[lesion]).query(raw)[0] if lesion.any() else np.zeros(len(raw))
    reference_length = max(float(np.ptp(raw, axis=0).max()), 1e-12)
    controls = np.column_stack((lesion.astype(float), retention, distance / reference_length))
    metadata = {'kind': kind, 'lesion_nodes': int(lesion.sum()), 'active_nodes': int(active.sum()),
                'removed_edges': int((~keep).sum()), 'remaining_edges': int(keep.sum()),
                'old_regions': old_regions, 'new_regions': int(copied.region_count),
                'fixed_reference_scale': reference_scale, 'reference_length_mm': reference_length,
                'control_feature_order': ['lesion', 'retained_neighbor_weight_fraction',
                                          'distance_to_lesion_over_fixed_length', 'elapsed_ms_over_1000'],
                'lesion_state_policy': 'event field/h held fixed; excluded from all fine edges and H pool',
                'old_parameters_frozen': True, 'physical_diffusion_added': False}
    return ControlledPureODE(copied, retained, torch.as_tensor(active, device=device),
                             torch.as_tensor(parent, device=device), positions,
                             torch.as_tensor(controls, dtype=dtype, device=device), metadata)
