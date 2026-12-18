# 主模型 PureGraphODE：用 GRU 把 0–500 ms 历史编码成初始状态，再对 V、Ca、局部状态 h 和可选区域记忆 H 的导数做积分。
"""Direct graph neural ODE with optional regional memory; all rates are per ms."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.common.graph_ode import GraphLayer, graph_mean, rk4_step
from models.common.integrators import heun_step


class PureGraphODE(nn.Module):
    """History encoder followed by jointly integrated direct derivatives of u, h and H.

    The GRU is used only to encode observed history. Future dynamics use two
    graph-network heads directly, without a discrete next-state operator.
    Region means of the field and the local state drive H.
    """

    def __init__(self, node_count, region_count=0, width=64, graph_layers=2,
                 history_steps=16, step_ms=1.0, memory_mode='none', memory_dim=24,
                 memory_constraint='none', context_gain=0.25,
                 field_rate_scale=(0.35, 0.125), hidden_rate_scale=0.5, solver='rk4',
                 checkpoint_interval=1, rhs_checkpoint=True):
        super().__init__()
        self.solver = solver
        self.checkpoint_interval = int(checkpoint_interval)
        self.rhs_checkpoint = bool(rhs_checkpoint)
        self.node_count, self.region_count, self.width = node_count, region_count, width
        self.history_steps, self.step_ms = history_steps, float(step_ms)
        self.memory_mode, self.memory_dim = memory_mode, memory_dim
        self.model_type = 'pure_graph_ode_v1'
        self.memory_constraint, self.context_gain = memory_constraint, float(context_gain)
        self.hidden_rate_scale = float(hidden_rate_scale)
        self.register_buffer('field_rate_scale', torch.tensor(field_rate_scale, dtype=torch.float32))
        self.observation_encoder = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        self.history_cell = nn.GRUCell(width, width)
        self.state_encoder = nn.Sequential(nn.Linear(width + 8, width), nn.SiLU(), nn.Linear(width, width))
        self.graph_layers = nn.ModuleList(GraphLayer(width) for _ in range(graph_layers))
        self.field_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        self.hidden_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        for head in (self.field_head, self.hidden_head):
            nn.init.normal_(head[-1].weight, std=0.001)
            nn.init.zeros_(head[-1].bias)
        if memory_mode != 'none':
            self.groups, self.group_width = 3, memory_dim // 3
            self.register_buffer('region_index', torch.zeros(node_count, dtype=torch.long))
            self.register_buffer('counts', torch.ones(region_count))
            self.register_buffer('laplacian', torch.zeros(region_count, region_count))
            self.register_buffer('region_coords', torch.zeros(region_count, 2))
            self.drive_net = nn.Sequential(nn.Linear(width + 4, 32), nn.Tanh(),
                                           nn.Linear(32, memory_dim), nn.Tanh())
            self.feedback_weight = nn.Parameter(torch.randn(3, self.group_width, self.group_width) * 0.35)
            self.context_to_local = nn.Linear(memory_dim, width, bias=False)
            nn.init.zeros_(self.context_to_local.weight)
            self.raw_tau = nn.Parameter(torch.logit((torch.tensor([20.0, 80.0, 250.0]) - 10.0) / 390.0))
            self.raw_diffusion = nn.Parameter(torch.full((3,), -math.log(2.0)))

    def config(self):
        config = {'model_type': self.model_type, 'node_count': self.node_count, 'region_count': self.region_count,
                  'width': self.width, 'graph_layers': len(self.graph_layers), 'history_steps': self.history_steps,
                  'step_ms': self.step_ms, 'memory_mode': self.memory_mode, 'memory_dim': self.memory_dim,
                  'memory_constraint': self.memory_constraint, 'context_gain': self.context_gain,
                  'field_rate_scale': self.field_rate_scale.detach().cpu().tolist(),
                  'hidden_rate_scale': self.hidden_rate_scale}
        if self.solver != 'rk4':
            config['solver'] = self.solver
        if self.checkpoint_interval != 1:
            config['checkpoint_interval'] = self.checkpoint_interval
        if not self.rhs_checkpoint:
            config['rhs_checkpoint'] = False
        return config

    def set_geometry(self, geometry):
        for name in ('region_index', 'counts', 'laplacian', 'region_coords'):
            destination = getattr(self, name)
            destination.copy_(geometry[name].to(destination))

    def pool(self, value):
        pooled = value.new_zeros(value.shape[0], self.region_count, value.shape[-1])
        return pooled.index_add(1, self.region_index, value) / self.counts[None, :, None]

    def drive(self, field, local):
        centers = self.region_coords[None].expand(field.shape[0], -1, -1)
        return self.drive_net(torch.cat((self.pool(field), self.pool(local), centers), dim=-1))

    def rates(self):
        return (10.0 + 390.0 * self.raw_tau.sigmoid()).reciprocal(), 0.03 * self.raw_diffusion.sigmoid()

    def feedback_bound(self):
        absolute = self.feedback_weight.abs()
        product = absolute.sum(-1).amax(-1) * absolute.sum(-2).amax(-1)
        return product.clamp_min(torch.finfo(product.dtype).tiny).sqrt()

    def feedback_matrix(self):
        weight = self.feedback_weight
        if self.memory_constraint == 'hard':
            weight = weight / self.feedback_bound().clamp_min(1.0)[:, None, None]
        return weight

    def memory_rhs(self, memory, drive):
        grouped = memory.reshape(*memory.shape[:-1], self.groups, self.group_width)
        feedback = torch.einsum('brgi,goi->brgo', grouped, self.feedback_matrix()).tanh()
        gamma, diffusion = self.rates()
        local = (drive.reshape_as(grouped) - grouped + 0.5 * feedback) * gamma[None, None, :, None]
        spatial = torch.matmul(self.laplacian, memory).reshape_as(grouped) * diffusion[None, None, :, None]
        return (local - spatial).reshape_as(memory)

    def pack(self, fine, memory):
        if self.memory_mode == 'none':
            return fine
        return torch.cat((fine, F.pad(memory, (0, fine.shape[-1] - self.memory_dim))), dim=1)

    def field(self, state):
        return state[:, :self.node_count, :2]

    def global_state(self, state):
        if self.memory_mode == 'none':
            return state.new_zeros(state.shape[0], 0, self.memory_dim)
        return state[:, self.node_count:, :self.memory_dim]

    def history_step(self, local, memory, field, delta):
        observation = self.observation_encoder(torch.cat((field, delta), dim=-1))
        local = self.history_cell(observation.reshape(-1, self.width), local.reshape(-1, self.width)).reshape_as(local)
        if self.memory_mode != 'none':
            drive = self.drive(field, local)
            memory = rk4_step(lambda value: self.memory_rhs(value, drive), memory, 2.0)
        return local, memory

    def initial_state(self, history):
        batch, frames = history.shape[:2]
        local = history.new_zeros(batch, self.node_count, self.width)
        memory = history.new_zeros(batch, self.region_count, self.memory_dim)
        gradient_start = max(0, frames - self.history_steps) if self.training else 0
        previous = history[:, 0]
        for index in range(frames):
            field = history[:, index]
            delta = torch.zeros_like(field) if index == 0 else field - previous
            if self.training and index < gradient_start:
                with torch.no_grad():
                    local, memory = self.history_step(local, memory, field, delta)
                local, memory = local.detach(), memory.detach()
            elif self.training and torch.is_grad_enabled():
                local, memory = checkpoint(self.history_step, local, memory, field, delta, use_reentrant=False)
            else:
                local, memory = self.history_step(local, memory, field, delta)
            previous = field
        return self.pack(torch.cat((history[:, -1], local), dim=-1), memory)

    def _rhs(self, state, coords, adjacency):
        field, local = self.field(state), state[:, :self.node_count, 2:]
        memory, memory_derivative = self.global_state(state), None
        effective_local = local
        if self.memory_mode != 'none':
            memory_derivative = self.memory_rhs(memory, self.drive(field, local))
            conditioning = self.context_gain * self.context_to_local(memory).tanh()[:, self.region_index]
            effective_local = local + conditioning
        neighbor = graph_mean(field, adjacency)
        positions = coords.unsqueeze(0).expand(field.shape[0], -1, -1)
        features = self.state_encoder(torch.cat((field, effective_local, neighbor, neighbor - field, positions), dim=-1))
        for layer in self.graph_layers:
            features = layer(features, adjacency)
        field_derivative = self.field_head(features).tanh() * self.field_rate_scale
        hidden_derivative = self.hidden_head(features).tanh() * self.hidden_rate_scale
        return self.pack(torch.cat((field_derivative, hidden_derivative), dim=-1), memory_derivative)

    def rhs(self, state, coords, adjacency):
        if self.rhs_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._rhs, state, coords, adjacency, use_reentrant=False)
        return self._rhs(state, coords, adjacency)

    def advance(self, state, coords, adjacency, duration_ms, step_ms=None):
        step = self.step_ms if step_ms is None else float(step_ms)
        if duration_ms == 0:
            return state
        count = max(1, math.ceil(duration_ms / step))
        stepper = rk4_step if self.solver == 'rk4' else heun_step
        for _ in range(count):
            state = stepper(lambda value: self.rhs(value, coords, adjacency), state, duration_ms / count)
        return state

    def _forecast_chunk(self, state, coords, adjacency, durations, step_ms):
        fields = []
        for duration in durations:
            state = self.advance(state, coords, adjacency, duration, step_ms)
            fields.append(self.field(state))
        return state, torch.stack(fields, dim=1)

    def _advance_grid(self, state, coords, adjacency, steps, step_ms):
        stepper = rk4_step if self.solver == 'rk4' else heun_step
        for _ in range(steps):
            state = stepper(lambda value: self.rhs(value, coords, adjacency), state, step_ms)
        return state

    def _forecast_on_grid(self, state, coords, adjacency, times_ms, step_ms, checkpoint_steps):
        completed, output = 0, []
        for offset in times_ms:
            target = math.floor(float(offset) / step_ms)
            steps = target - completed
            if steps:
                arguments = (state, coords, adjacency, steps, step_ms)
                state = (checkpoint(self._advance_grid, *arguments, use_reentrant=False)
                         if checkpoint_steps and self.training and torch.is_grad_enabled()
                         else self._advance_grid(*arguments))
            remainder = float(offset) - target * step_ms
            queried = state
            if remainder:
                arguments = (state, coords, adjacency, 1, remainder)
                queried = (checkpoint(self._advance_grid, *arguments, use_reentrant=False)
                           if checkpoint_steps and self.training and torch.is_grad_enabled()
                           else self._advance_grid(*arguments))
            output.append(self.field(queried))
            completed = target
        return torch.stack(output, dim=1)

    def forecast(self, history, coords, adjacency, times_ms, step_ms=None, checkpoint_steps=False):
        """Integrate to offsets in ms after the final observed frame."""
        state, previous, output = self.initial_state(history), 0.0, []
        step = self.step_ms if step_ms is None else float(step_ms)
        if any(not (float(offset) / step).is_integer() for offset in times_ms):
            return self._forecast_on_grid(state, coords, adjacency, times_ms, step, checkpoint_steps)
        if self.checkpoint_interval > 1:
            for start in range(0, len(times_ms), self.checkpoint_interval):
                offsets = tuple(times_ms[start:start + self.checkpoint_interval])
                durations = tuple(b - a for a, b in zip((previous,) + offsets, offsets))
                arguments = (state, coords, adjacency, durations, step_ms)
                if checkpoint_steps and self.training and torch.is_grad_enabled():
                    state, fields = checkpoint(self._forecast_chunk, *arguments, use_reentrant=False)
                else:
                    state, fields = self._forecast_chunk(*arguments)
                output.append(fields)
                previous = offsets[-1]
            return torch.cat(output, dim=1)
        for offset in times_ms:
            if checkpoint_steps and self.training and torch.is_grad_enabled():
                state = checkpoint(self.advance, state, coords, adjacency, offset - previous, step_ms, use_reentrant=False)
            else:
                state = self.advance(state, coords, adjacency, offset - previous, step_ms)
            output.append(self.field(state))
            previous = offset
        return torch.stack(output, dim=1)

    def rollout(self, history, coords, adjacency, steps, clamp=False, checkpoint_steps=False):
        """Return fields every 2 ms; clamp is a compatibility argument, with no clipping."""
        return self.forecast(history, coords, adjacency, [2.0 * index for index in range(1, steps + 1)],
                             checkpoint_steps=checkpoint_steps)


MODELS = {'pure_graph_ode_v1': PureGraphODE}
