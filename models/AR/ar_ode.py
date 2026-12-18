# AR 族模型：自回归单步算子 ReferenceOperator，由它改成连续时间的 GraphMemoryODE，和带区域记忆的 SpatialMemoryODE。
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.common.graph_ode import GraphLayer, graph_mean, rk4_step


class ReferenceOperator(nn.Module):
    """AR one-step operator on the fixed reference graph: GRU memory, state and coordinate branches,
    sparse graph convolutions and a bounded V/Ca increment. Also the B and G networks of the neural ODE."""

    model_type = "reference_ar_v1"

    def __init__(self, history_steps=64, width=64, graph_layers=2, geometry_dim=0,
                 max_delta_v=0.7, max_delta_ca=0.25, max_diffusion=0.5):
        super().__init__()
        self.history_steps = history_steps
        self.width = width
        self.observation_encoder = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        self.memory_cell = nn.GRUCell(width, width)
        self.state_branch = nn.Sequential(nn.Linear(width + 6, width), nn.SiLU(), nn.Linear(width, width),
                                          nn.SiLU(), nn.Linear(width, width))
        self.coordinate_trunk = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width),
                                              nn.SiLU(), nn.Linear(width, width))
        self.fusion_norm = nn.LayerNorm(width)
        self.graph_layers = nn.ModuleList(GraphLayer(width) for _ in range(graph_layers))
        self.delta_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        self.register_buffer("max_delta", torch.tensor([max_delta_v, max_delta_ca]))
        self.register_buffer("max_diffusion", torch.tensor(float(max_diffusion)))
        self.raw_diffusion = nn.Parameter(torch.tensor(0.2))

    def config(self):
        return {"model_type": self.model_type, "history_steps": self.history_steps, "width": self.width,
                "graph_layers": len(self.graph_layers), "geometry_dim": 0,
                "max_delta_v": float(self.max_delta[0]), "max_delta_ca": float(self.max_delta[1]),
                "max_diffusion": float(self.max_diffusion)}

    def update_memory(self, memory, state, delta):
        batch, nodes, _ = state.shape
        observation = self.observation_encoder(torch.cat((state, delta), dim=-1))
        memory = self.memory_cell(observation.reshape(batch * nodes, self.width), memory.reshape(batch * nodes, self.width))
        return memory.reshape(batch, nodes, self.width)

    def encode_history(self, history, checkpoint_steps=False):
        """Read every frame; during training only the last history_steps frames keep gradients."""
        batch, frames, nodes, _ = history.shape
        memory = history.new_zeros((batch, nodes, self.width))
        previous = history[:, 0]
        gradient_start = max(0, frames - self.history_steps) if self.training else 0
        for index in range(frames):
            state = history[:, index]
            delta = torch.zeros_like(state) if index == 0 else state - previous
            if self.training and index < gradient_start:
                with torch.no_grad():
                    memory = self.update_memory(memory, state, delta)
                memory = memory.detach()
            elif checkpoint_steps and self.training:
                memory = checkpoint(self.update_memory, memory, state, delta, use_reentrant=False)
            else:
                memory = self.update_memory(memory, state, delta)
            previous = state
        return memory

    def decode_step(self, current, memory, coords, adjacency):
        """One 2 ms step: current + learned bounded increment + explicit V diffusion."""
        neighbor = graph_mean(current, adjacency)
        branch = self.state_branch(torch.cat((memory, current, neighbor, neighbor - current), dim=-1))
        coords = coords.unsqueeze(0).expand(current.shape[0], -1, -1)
        trunk = self.coordinate_trunk(torch.cat((coords, coords.new_ones((*coords.shape[:2], 1))), dim=-1))
        features = self.fusion_norm(branch * (1.0 + trunk))
        for layer in self.graph_layers:
            features = layer(features, adjacency)
        learned_delta = torch.tanh(self.delta_head(features)) * self.max_delta
        diffusion = self.max_diffusion * torch.tanh(self.raw_diffusion).square()
        diffusion_delta = torch.stack((diffusion * (neighbor[..., 0] - current[..., 0]),
                                       torch.zeros_like(current[..., 1])), dim=-1)
        return current + learned_delta + diffusion_delta

    def rollout(self, history, coords, adjacency, steps, clamp=False, checkpoint_steps=False):
        memory = self.encode_history(history, checkpoint_steps)
        current = history[:, -1]
        predictions = []
        for index in range(steps):
            if checkpoint_steps and self.training:
                next_state = checkpoint(self.decode_step, current, memory, coords, adjacency, use_reentrant=False)
            else:
                next_state = self.decode_step(current, memory, coords, adjacency)
            if clamp:
                next_state = next_state.clamp(0.0, 1.0)
            predictions.append(next_state)
            if index + 1 < steps:
                delta = next_state - current
                if checkpoint_steps and self.training:
                    memory = checkpoint(self.update_memory, memory, next_state, delta, use_reentrant=False)
                else:
                    memory = self.update_memory(memory, next_state, delta)
                current = next_state
        return torch.stack(predictions, dim=1)


class GraphMemoryODE(nn.Module):
    """Per node state [V, Ca, h]; du/dt = B(u, h)/2 ms and dh/dt = (G(h, u, B) - h)/tau, integrated with RK4."""

    model_type = "graph_memory_ode_v1"

    def __init__(self, reference_config, step_ms=1.0):
        super().__init__()
        self.backbone = ReferenceOperator(**{key: value for key, value in reference_config.items() if key != "model_type"})
        self.step_ms = float(step_ms)
        self.raw_memory_tau = nn.Parameter(torch.tensor(-math.log(2.0)))

    def config(self):
        return {"model_type": self.model_type, "reference_config": self.backbone.config(), "step_ms": self.step_ms}

    def initial_state(self, history):
        memory = self.backbone.encode_history(history, checkpoint_steps=self.training)
        return torch.cat((history[:, -1], memory), dim=-1)

    def field(self, state):
        return state[..., :2]

    def rhs(self, state, coords, adjacency):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._rhs, state, coords, adjacency, use_reentrant=False)
        return self._rhs(state, coords, adjacency)

    def _rhs(self, state, coords, adjacency):
        field, memory = state[..., :2], state[..., 2:]
        increment = self.backbone.decode_step(field, memory, coords, adjacency) - field
        target_memory = self.backbone.update_memory(memory, field, increment)
        tau = 1.0 + 3.0 * self.raw_memory_tau.sigmoid()
        return torch.cat((increment / 2.0, (target_memory - memory) / tau), dim=-1)

    def advance(self, state, coords, adjacency, duration_ms, step_ms=None):
        count = max(1, math.ceil(duration_ms / (self.step_ms if step_ms is None else step_ms)))
        for _ in range(count):
            state = rk4_step(lambda value: self.rhs(value, coords, adjacency), state, duration_ms / count)
        return state

    def forecast(self, history, coords, adjacency, times_ms, step_ms=None, checkpoint_steps=False):
        """Fields at the given offsets (ms) after the last observed frame."""
        state, previous, output = self.initial_state(history), 0.0, []
        for time in times_ms:
            if checkpoint_steps and self.training:
                state = checkpoint(self.advance, state, coords, adjacency, time - previous, step_ms, use_reentrant=False)
            else:
                state = self.advance(state, coords, adjacency, time - previous, step_ms)
            output.append(self.field(state))
            previous = time
        return torch.stack(output, dim=1)

    def rollout(self, history, coords, adjacency, steps, clamp=False, checkpoint_steps=False):
        return self.forecast(history, coords, adjacency, [2.0 * k for k in range(1, steps + 1)],
                             checkpoint_steps=checkpoint_steps)


class SpatialMemoryODE(GraphMemoryODE):
    model_type = 'spatial_memory_ode_v1'

    def __init__(self, reference_config, node_count, region_count, memory_mode='multi',
                 memory_dim=24, memory_constraint='none', step_ms=1.0, context_gain=0.25):
        super().__init__(reference_config, step_ms)
        self.node_count, self.region_count = node_count, region_count
        self.memory_mode, self.memory_dim = memory_mode, memory_dim
        self.memory_constraint, self.context_gain = memory_constraint, context_gain
        self.groups = 3
        self.group_width = memory_dim // self.groups
        self.register_buffer('region_index', torch.zeros(node_count, dtype=torch.long))
        self.register_buffer('counts', torch.ones(region_count))
        self.register_buffer('laplacian', torch.zeros(region_count, region_count))
        self.register_buffer('region_coords', torch.zeros(region_count, 2))
        self.drive_net = nn.Sequential(nn.Linear(self.backbone.width + 4, 32), nn.Tanh(),
                                       nn.Linear(32, memory_dim), nn.Tanh())
        self.feedback_weight = nn.Parameter(torch.randn(self.groups, self.group_width, self.group_width) * 0.35)
        self.context_to_local = nn.Linear(memory_dim, self.backbone.width, bias=False)
        nn.init.zeros_(self.context_to_local.weight)
        initial_tau = torch.tensor([20.0, 80.0, 250.0] if memory_mode == 'multi' else [80.0] * 3)
        self.raw_tau = nn.Parameter(torch.logit((initial_tau - 10.0) / 390.0))
        self.raw_diffusion = nn.Parameter(torch.full((self.groups,), -math.log(2.0)))

    def config(self):
        return {'model_type': self.model_type, 'reference_config': self.backbone.config(),
                'node_count': self.node_count, 'region_count': self.region_count,
                'memory_mode': self.memory_mode, 'memory_dim': self.memory_dim,
                'memory_constraint': self.memory_constraint, 'step_ms': self.step_ms,
                'context_gain': self.context_gain}

    def set_geometry(self, geometry):
        for name in ('region_index', 'counts', 'laplacian', 'region_coords'):
            getattr(self, name).copy_(geometry[name].to(getattr(self, name)))

    def pool(self, value):
        pooled = value.new_zeros(value.shape[0], self.region_count, value.shape[-1])
        return pooled.index_add(1, self.region_index, value) / self.counts[None, :, None]

    def drive(self, field, local):
        centers = self.region_coords[None].expand(field.shape[0], -1, -1)
        return self.drive_net(torch.cat((self.pool(field), self.pool(local), centers), dim=-1))

    def rates(self):
        tau = 10.0 + 390.0 * self.raw_tau.sigmoid()
        if self.memory_mode == 'single':
            tau = tau.mean().expand_as(tau)
        return tau.reciprocal(), 0.03 * self.raw_diffusion.sigmoid()

    def feedback_bound(self):
        absolute = self.feedback_weight.abs()
        product = absolute.sum(-1).amax(-1) * absolute.sum(-2).amax(-1)
        return product.clamp_min(torch.finfo(product.dtype).tiny).sqrt()

    def feedback_matrix(self):
        weight = self.feedback_weight
        if self.memory_constraint == 'hard':
            weight = weight / self.feedback_bound().clamp_min(1.0)[:, None, None]
        return weight

    def regularization(self):
        if self.memory_constraint != 'soft':
            return self.feedback_weight.new_zeros(())
        return torch.relu(self.feedback_bound() - 1.0).square().mean()

    def memory_rhs(self, memory, drive):
        grouped = memory.reshape(*memory.shape[:-1], self.groups, self.group_width)
        feedback = torch.einsum('brgi,goi->brgo', grouped, self.feedback_matrix()).tanh()
        gamma, diffusion = self.rates()
        local = (drive.reshape_as(grouped) - grouped + 0.5 * feedback) * gamma[None, None, :, None]
        spatial = torch.matmul(self.laplacian, memory).reshape_as(grouped) * diffusion[None, None, :, None]
        return (local - spatial).reshape_as(memory)

    def pack(self, fine, memory):
        return torch.cat((fine, F.pad(memory, (0, fine.shape[-1] - self.memory_dim))), dim=1)

    def field(self, state):
        return state[:, :self.node_count, :2]

    def global_state(self, state):
        return state[:, self.node_count:, :self.memory_dim]

    def history_step(self, local, memory, field, delta):
        local = self.backbone.update_memory(local, field, delta)
        if self.memory_mode != 'spatial':
            drive = self.drive(field, local)
            k1 = self.memory_rhs(memory, drive)
            k2 = self.memory_rhs(memory + k1, drive)
            k3 = self.memory_rhs(memory + k2, drive)
            k4 = self.memory_rhs(memory + 2 * k3, drive)
            memory = memory + (k1 + 2 * k2 + 2 * k3 + k4) / 3
        return local, memory

    def initial_state(self, history):
        batch, frames, _, _ = history.shape
        local = history.new_zeros(batch, self.node_count, self.backbone.width)
        memory = history.new_zeros(batch, self.region_count, self.memory_dim)
        gradient_start = max(0, frames - self.backbone.history_steps) if self.training else 0
        previous = history[:, 0]
        for index in range(frames):
            field = history[:, index]
            delta = torch.zeros_like(field) if index == 0 else field - previous
            if self.training and index < gradient_start:
                with torch.no_grad():
                    local, memory = self.history_step(local, memory, field, delta)
                local, memory = local.detach(), memory.detach()
            elif self.training:
                local, memory = checkpoint(self.history_step, local, memory, field, delta, use_reentrant=False)
            else:
                local, memory = self.history_step(local, memory, field, delta)
            previous = field
        return self.pack(torch.cat((history[:, -1], local), dim=-1), memory)

    def _rhs(self, state, coords, adjacency):
        field, local = self.field(state), state[:, :self.node_count, 2:]
        memory = self.global_state(state)
        drive = self.drive(field, local)
        if self.memory_mode == 'spatial':
            context = drive - 0.5 * torch.matmul(self.laplacian, drive)
            memory_derivative = torch.zeros_like(memory)
        else:
            context = memory
            memory_derivative = self.memory_rhs(memory, drive)
        conditioning = self.context_gain * self.context_to_local(context).tanh()[:, self.region_index]
        increment = self.backbone.decode_step(field, local + conditioning, coords, adjacency) - field
        target_local = self.backbone.update_memory(local, field, increment)
        tau = 1.0 + 3.0 * self.raw_memory_tau.sigmoid()
        return self.pack(torch.cat((increment / 2.0, (target_local - local) / tau), dim=-1), memory_derivative)


MODELS = {ReferenceOperator.model_type: ReferenceOperator, GraphMemoryODE.model_type: GraphMemoryODE,
          SpatialMemoryODE.model_type: SpatialMemoryODE}
