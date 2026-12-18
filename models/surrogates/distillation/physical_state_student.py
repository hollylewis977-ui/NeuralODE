# 带显式离子状态的学生模型：每 2 ms 一步，同时预测 V/Ca 和 19 个物理状态（主线不调用）。
"""Purely learned 2 ms transitions with explicit predicted ionic state.

The caller supplies a fresh PureGraphODE history encoder. All observed frames
enter its encoder; history_steps limits backward history, not the input window.
The local time path is a learned parameterization, not an ionic ODE solution.
"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.common.graph_ode import GraphLayer, graph_mean


class PhysicalStateStudent(nn.Module):
    model_type = 'physical_state_student_v1'
    step_ms = 2.
    q_names = ('m', 'h', 'j', 'oa', 'oi', 'ua', 'ui', 'xr', 'xs', 'd', 'f',
               'f_Ca', 'u', 'v', 'w', 'Na_i', 'K_i', 'Ca_up', 'Ca_rel')

    def __init__(self, encoder, coords, adjacency, voltage_update='linear'):
        super().__init__()
        self.encoder = copy.deepcopy(encoder).requires_grad_(True)
        self.node_count, self.width = encoder.node_count, encoder.width
        self.memory_mode = encoder.memory_mode
        self.voltage_update = voltage_update
        for name in ('state_encoder', 'graph_layers', 'field_head', 'hidden_head'):
            getattr(self.encoder, name).requires_grad_(False)
        reference = encoder.field_rate_scale
        self.register_buffer('coords', coords.detach().clone())
        self.register_buffer('adjacency', adjacency.detach().coalesce().clone())
        self.register_buffer('field_minimum', reference.new_tensor([-100., 0.]))
        self.register_buffer('field_scale', reference.new_tensor([150., .0012]))
        self.register_buffer('concentration_scale', reference.new_tensor([15., 150., 2., 2.]))
        self.register_buffer('q_scale', reference.new_tensor([1.] * 15 + [15., 150., 2., 2.]))
        inputs = 2 + self.width + (encoder.memory_dim if self.memory_mode != 'none' else 0)
        self.q_initial_head = nn.Sequential(nn.Linear(inputs, self.width), nn.SiLU(),
                                            nn.Linear(self.width, 19)).to(reference)
        self.q_to_local = nn.Linear(19, self.width, bias=False).to(reference)
        self.state_encoder = copy.deepcopy(encoder.state_encoder).requires_grad_(True)
        self.graph_layers = copy.deepcopy(encoder.graph_layers).requires_grad_(True)
        self.time_encoder = nn.Sequential(nn.Linear(1, self.width), nn.SiLU(),
                                          nn.Linear(self.width, self.width)).to(reference)
        self.path_head = nn.Sequential(nn.LayerNorm(self.width), nn.Linear(self.width, self.width),
                                       nn.SiLU(), nn.Linear(self.width, 41)).to(reference)
        self.hidden_head = copy.deepcopy(encoder.hidden_head).requires_grad_(True)
        with torch.no_grad():
            unit = reference.new_tensor(1.).expm1().log()
            nn.init.normal_(self.q_initial_head[-1].weight, std=.001)
            self.q_initial_head[-1].bias.zero_()
            self.q_initial_head[-1].bias[15:].fill_(unit)
            nn.init.normal_(self.path_head[-1].weight, std=.001)
            self.path_head[-1].bias.zero_()
            self.path_head[-1].bias[1].copy_(reference.new_tensor(.1).expm1().log())
            self.path_head[-1].bias[2].copy_(unit)
            self.path_head[-1].bias[18:41].fill_(unit)
        if self.memory_mode != 'none':
            self.encoder.context_to_local.requires_grad_(False)
            self.context_to_local = copy.deepcopy(encoder.context_to_local).requires_grad_(True)
            inputs = self.width + encoder.memory_dim + 4
            self.memory_head = nn.Sequential(nn.LayerNorm(inputs), nn.Linear(inputs, self.width),
                                             nn.SiLU(), nn.Linear(self.width, encoder.memory_dim)).to(reference)
            nn.init.zeros_(self.memory_head[-1].weight)
            nn.init.zeros_(self.memory_head[-1].bias)
        self.train()

    def initial_state(self, history):
        packed = self.encoder.initial_state(history)
        parts = [self.encoder.field(packed), packed[:, :self.node_count, 2:]]
        if self.memory_mode != 'none':
            parts.append(self.encoder.global_state(packed)[:, self.encoder.region_index])
        raw = self.q_initial_head(torch.cat(parts, -1))
        q = torch.cat((raw[..., :15].sigmoid(), F.softplus(raw[..., 15:]) * self.concentration_scale), -1)
        return packed, q

    def field(self, packed):
        return self.encoder.field(packed)

    def regularization(self):
        return self.coords.new_zeros(())

    def _features(self, state):
        packed, q = state
        field, local = self.encoder.field(packed), packed[:, :self.node_count, 2:]
        effective = local + self.q_to_local(q / self.q_scale)
        memory = None
        if self.memory_mode != 'none':
            memory = self.encoder.global_state(packed)
            effective = effective + self.encoder.context_gain * self.context_to_local(memory).tanh()[:, self.encoder.region_index]
        neighbor = graph_mean(field, self.adjacency)
        features = self.state_encoder(torch.cat((field, effective, neighbor, neighbor - field,
                                                self.coords[None].expand(field.shape[0], -1, -1)), -1))
        for layer in self.graph_layers:
            features = layer(features, self.adjacency)
        return field, local, memory, features

    def _path_values(self, field, q, features, tau_ms):
        tau = torch.as_tensor(tau_ms, device=field.device, dtype=field.dtype)
        time = torch.ones_like(field[..., :1]) * (tau / self.step_ms)
        raw = self.path_head(features + self.time_encoder(time))
        voltage = field[..., :1] + tau * self.encoder.field_rate_scale[0] * raw[..., :1].tanh()
        if self.voltage_update == 'box':
            rate = self.encoder.field_rate_scale[0] * raw[..., :1].tanh()
            displacement = tau * rate
            available = torch.where(rate >= 0, 1. - field[..., :1], field[..., :1])
            voltage = (field[..., :1] + available * displacement
                       / (available + displacement.abs() + torch.finfo(field.dtype).eps))

        def blend(anchor, target, rate):
            weight = -torch.expm1(-tau * F.softplus(rate))
            return (1. - weight) * anchor + weight * target

        calcium = blend(field[..., 1:2], F.softplus(raw[..., 1:2]), raw[..., 2:3])
        gates = blend(q[..., :15], raw[..., 3:18].sigmoid(), raw[..., 18:33])
        concentrations = blend(q[..., 15:], F.softplus(raw[..., 33:37]) * self.concentration_scale,
                               raw[..., 37:41])
        return torch.cat((voltage, calcium), -1), torch.cat((gates, concentrations), -1)

    def physical_path(self, state, tau_ms):
        """Return [B,N,21] in mV/mM for scalar tau in [0,2] ms; tau is differentiable."""
        field, _, _, features = self._features(state)
        field, q = self._path_values(field, state[1], features, tau_ms)
        physical = field * self.field_scale + self.field_minimum
        return torch.cat((physical[..., :1], q[..., :17], physical[..., 1:2], q[..., 17:]), -1)

    def step(self, state):
        field, local, memory, features = self._features(state)
        next_field, next_q = self._path_values(field, state[1], features, self.step_ms)
        next_local = local + self.step_ms * self.encoder.hidden_rate_scale * self.hidden_head(features).tanh()
        fine = torch.cat((next_field, next_local), -1)
        next_packed = fine
        if self.memory_mode != 'none':
            inputs = torch.cat((memory, self.encoder.pool(field), self.encoder.pool(local),
                                self.encoder.region_coords[None].expand(field.shape[0], -1, -1)), -1)
            next_memory = memory + .1 * self.memory_head(inputs).tanh()
            next_packed = self.encoder.pack(fine, next_memory)
        return (next_packed, next_q), next_field

    def rollout_state(self, state, steps, checkpoint_steps=False):
        fields = []
        for _ in range(steps):
            if checkpoint_steps and self.training and torch.is_grad_enabled():
                state, field = checkpoint(self.step, state, use_reentrant=False)
            else:
                state, field = self.step(state)
            fields.append(field)
        return state, torch.stack(fields, dim=1)

    def rollout(self, history, coords, adjacency, steps, checkpoint_steps=False):
        return self.rollout_state(self.initial_state(history), steps, checkpoint_steps)[1]

    def forward(self, history, steps=750):
        return self.rollout(history, self.coords, self.adjacency, steps)

    def config(self):
        return {'model_type': self.model_type, 'encoder_config': self.encoder.config(),
                'voltage_update': self.voltage_update,
                'step_ms': self.step_ms, 'physical_concentration_scales': self.concentration_scale.detach().cpu().tolist()}


class ARPhysicalStateStudent(PhysicalStateStudent):
    """Full AR backbone with learned q feedback and a training-only local path.

    Zero feedback preserves the original AR field map at calcium_floor=0.
    Positive calcium_floor changes its deployment clamp explicitly. The carried
    GRU state is updated after every output, including the last requested one.
    No ionic solver or physical RHS is used by this model.
    """

    model_type = 'ar_physical_state_student_v1'

    def __init__(self, encoder, coords, adjacency, calcium_floor=1e-6):
        nn.Module.__init__(self)
        self.encoder = copy.deepcopy(encoder).requires_grad_(True)
        self.node_count, self.width = len(coords), encoder.width
        self.memory_mode, self.calcium_floor = 'none', float(calcium_floor)
        reference = self.encoder.max_delta
        self.register_buffer('coords', coords.detach().clone())
        self.register_buffer('adjacency', adjacency.detach().coalesce().clone())
        self.register_buffer('field_minimum', reference.new_tensor([-100., 0.]))
        self.register_buffer('field_scale', reference.new_tensor([150., .0012]))
        self.register_buffer('concentration_scale', reference.new_tensor([15., 150., 2., 2.]))
        self.register_buffer('q_scale', reference.new_tensor([1.] * 15 + [15., 150., 2., 2.]))
        self.q_initial_head = nn.Sequential(nn.Linear(2 + self.width, self.width), nn.SiLU(),
                                            nn.Linear(self.width, 19)).to(reference)
        self.q_to_local = nn.Linear(19, self.width, bias=False).to(reference)
        self.q_path_head = nn.Sequential(nn.Linear(2 + self.width + 19 + 1, self.width), nn.SiLU(),
                                         nn.Linear(self.width, 38)).to(reference)
        with torch.no_grad():
            unit = reference.new_tensor(1.).expm1().log()
            nn.init.zeros_(self.q_to_local.weight)
            nn.init.normal_(self.q_initial_head[-1].weight, std=.001)
            self.q_initial_head[-1].bias.zero_()
            self.q_initial_head[-1].bias[15:].fill_(unit)
            nn.init.normal_(self.q_path_head[-1].weight, std=.001)
            self.q_path_head[-1].bias.zero_()
            self.q_path_head[-1].bias[15:19].fill_(unit)
            self.q_path_head[-1].bias[19:].fill_(unit)
        self.train()

    def field(self, packed):
        return packed[..., :2]

    def regularization(self):
        return self.field_scale.new_zeros(())

    def q_initial(self, field, local):
        """Node-local q initialization; accepts selected nodes without a graph."""
        raw = self.q_initial_head(torch.cat((field, local), -1))
        return torch.cat((raw[..., :15].sigmoid(), F.softplus(raw[..., 15:]) * self.concentration_scale), -1)

    def initial_state(self, history):
        local = self.encoder.encode_history(history, checkpoint_steps=self.training and torch.is_grad_enabled())
        field = history[:, -1]
        return torch.cat((field, local), -1), self.q_initial(field, local)

    def _effective_local(self, local, q):
        return local + .1 * self.q_to_local(q / self.q_scale).tanh()

    def predict_q(self, field, local, q, tau_ms):
        """Learned q path in ms, independent of coordinates and adjacency."""
        tau = torch.as_tensor(tau_ms, device=field.device, dtype=field.dtype)
        time = torch.ones_like(field[..., :1]) * (tau / self.step_ms)
        raw = self.q_path_head(torch.cat((field, self._effective_local(local, q), q / self.q_scale, time), -1))
        target = torch.cat((raw[..., :15].sigmoid(), F.softplus(raw[..., 15:19]) * self.concentration_scale), -1)
        weight = -torch.expm1(-tau * F.softplus(raw[..., 19:]))
        return (1. - weight) * q + weight * target

    def _next_field(self, field, local, q):
        effective = self._effective_local(local, q)
        predicted = self.encoder.decode_step(field, effective, self.coords, self.adjacency).clamp(0., 1.)
        predicted = torch.cat((predicted[..., :1], predicted[..., 1:2].clamp_min(self.calcium_floor)), -1)
        return predicted, effective

    def step(self, state):
        packed, q = state
        field, local = self.field(packed), packed[..., 2:]
        following, effective = self._next_field(field, local, q)
        next_local = self.encoder.update_memory(effective, following, following - field)
        next_q = self.predict_q(field, local, q, self.step_ms)
        return (torch.cat((following, next_local), -1), next_q), following

    def physical_path(self, state, tau_ms):
        packed, q = state
        field, local = self.field(packed), packed[..., 2:]
        following, _ = self._next_field(field, local, q)
        tau = torch.as_tensor(tau_ms, device=field.device, dtype=field.dtype)
        fraction = tau / self.step_ms
        visible = ((1. - fraction) * field + fraction * following) * self.field_scale + self.field_minimum
        hidden = self.predict_q(field, local, q, tau)
        return torch.cat((visible[..., :1], hidden[..., :17], visible[..., 1:2], hidden[..., 17:]), -1)

    def config(self):
        return {'model_type': self.model_type, 'encoder_config': self.encoder.config(),
                'calcium_floor': self.calcium_floor, 'step_ms': self.step_ms,
                'physical_concentration_scales': self.concentration_scale.detach().cpu().tolist()}


class JointStateMapStudent(nn.Module):
    """Learned full-graph 2 ms map; its future state is physical Q21 only."""

    model_type = 'joint_state_map_student_v1'
    step_ms = 2.
    q_names = PhysicalStateStudent.q_names

    def __init__(self, initializer, width=64, graph_layers=2, freeze_initializer=False):
        super().__init__()
        self.node_count, self.width = initializer.node_count, width
        self.memory_mode = 'none'
        self.freeze_initializer = freeze_initializer
        self.initializer_config = initializer.config()
        self.history_encoder = copy.deepcopy(initializer.encoder).requires_grad_(False)
        self.q_initial_head = copy.deepcopy(initializer.q_initial_head).requires_grad_(not freeze_initializer)
        for name in ('observation_encoder', 'memory_cell'):
            getattr(self.history_encoder, name).requires_grad_(not freeze_initializer)
        reference = initializer.field_scale
        self.register_buffer('coords', initializer.coords.detach().clone())
        self.register_buffer('adjacency', initializer.adjacency.detach().coalesce().clone())
        self.register_buffer('field_minimum', initializer.field_minimum.detach().clone())
        self.register_buffer('field_scale', reference.detach().clone())
        self.register_buffer('q_scale', initializer.q_scale.detach().clone())
        self.register_buffer('concentration_scale', initializer.concentration_scale.detach().clone())
        self.register_buffer('state_minimum', reference.new_tensor([-100.] + [0.] * 20))
        self.register_buffer('state_scale', reference.new_tensor([150.] + [1.] * 15 + [15., 150., .0012, 2., 2.]))
        self.state_encoder = nn.Sequential(nn.LayerNorm(65), nn.Linear(65, width), nn.SiLU(),
                                           nn.Linear(width, width)).to(reference)
        self.graph_layers = nn.ModuleList(GraphLayer(width) for _ in range(graph_layers)).to(reference)
        self.map_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                      nn.Linear(width, 36)).to(reference)
        nn.init.normal_(self.map_head[-1].weight, std=.001)
        nn.init.zeros_(self.map_head[-1].bias)
        with torch.no_grad():
            self.map_head[-1].bias[16:31].fill_(-3.)

    def train(self, mode=True):
        super().train(mode)
        self.history_encoder.train(mode and not self.freeze_initializer)
        return self

    def initial_state(self, history):
        local = self.history_encoder.encode_history(history, checkpoint_steps=self.training and torch.is_grad_enabled())
        raw = self.q_initial_head(torch.cat((history[:, -1], local), -1))
        q = torch.cat((raw[..., :15].sigmoid(), F.softplus(raw[..., 15:]) * self.concentration_scale), -1)
        field = history[:, -1] * self.field_scale + self.field_minimum
        return torch.cat((field[..., :1], q[..., :17], field[..., 1:2], q[..., 17:]), -1)

    def field(self, state):
        return (state[..., [0, 18]] - self.field_minimum) / self.field_scale

    def regularization(self):
        return self.field_scale.new_zeros(())

    def map_features(self, state):
        normalized = (state - self.state_minimum) / self.state_scale
        neighbor = graph_mean(normalized, self.adjacency)
        features = self.state_encoder(torch.cat((normalized, neighbor, neighbor - normalized,
                                                 self.coords[None].expand(state.shape[0], -1, -1)), -1))
        for layer in self.graph_layers:
            features = layer(features, self.adjacency)
        return features

    def step(self, state):
        raw = self.map_head(self.map_features(state))
        target, weight = raw[..., 1:16].sigmoid(), raw[..., 16:31].sigmoid()
        gates = (1. - weight) * state[..., 1:16] + weight * target
        concentrations = state[..., 16:] * raw[..., 31:36].exp()
        following = torch.cat((state[..., :1] + raw[..., :1] * self.state_scale[:1],
                               gates, concentrations), -1)
        return following, self.field(following)

    def rollout_state(self, state, steps, checkpoint_steps=False):
        fields = []
        for _ in range(steps):
            if checkpoint_steps and self.training and torch.is_grad_enabled():
                state, field = checkpoint(self.step, state, use_reentrant=False)
            else:
                state, field = self.step(state)
            fields.append(field)
        return state, torch.stack(fields, 1)

    def rollout(self, history, coords, adjacency, steps, checkpoint_steps=False):
        return self.rollout_state(self.initial_state(history), steps, checkpoint_steps)[1]

    def forward(self, history, steps=750):
        return self.rollout(history, self.coords, self.adjacency, steps)

    def config(self):
        return {'model_type': self.model_type, 'initializer_config': self.initializer_config,
                'width': self.width, 'graph_layers': len(self.graph_layers), 'step_ms': self.step_ms,
                'freeze_initializer': self.freeze_initializer, 'future_state': 'physical_full21_only',
                'gate_update': 'learned sigmoid target and sigmoid convex weight',
                'concentration_update': 'positive state times learned exponential ratio'}


class ConvexVoltageJointStateMapStudent(JointStateMapStudent):
    """Pure NN map preserving the configured V interval for inputs inside it."""

    model_type = 'convex_voltage_joint_state_map_student_v1'

    def __init__(self, initializer, width=64, graph_layers=2, freeze_initializer=False,
                 voltage_min=-120., voltage_max=80.):
        super().__init__(initializer, width, graph_layers, freeze_initializer)
        previous = self.map_head[-1]
        self.map_head[-1] = nn.Linear(width, 35).to(previous.weight)
        self.voltage_head = nn.Linear(width, 2).to(previous.weight)
        self.register_buffer('voltage_bounds', torch.tensor([voltage_min, voltage_max],
                             device=previous.weight.device, dtype=torch.float64))
        with torch.no_grad():
            self.map_head[-1].weight.copy_(previous.weight[1:36])
            self.map_head[-1].bias.copy_(previous.bias[1:36])
            self.voltage_head.weight.zero_()
            self.voltage_head.bias.zero_()
            self.voltage_head.bias[1] = math.log(math.expm1(-math.log1p(-.1) / self.step_ms))

    @classmethod
    def from_linear(cls, parent, voltage_min=-120., voltage_max=80.):
        from types import SimpleNamespace

        names = ('node_count', 'coords', 'adjacency', 'field_minimum', 'field_scale',
                 'q_scale', 'concentration_scale', 'q_initial_head')
        initializer = SimpleNamespace(**{name: getattr(parent, name) for name in names},
            encoder=parent.history_encoder, config=lambda: copy.deepcopy(parent.initializer_config))
        model = cls(initializer, parent.width, len(parent.graph_layers), parent.freeze_initializer,
                    voltage_min, voltage_max)
        values = model.state_dict()
        for name, value in parent.state_dict().items():
            if name not in ('map_head.3.weight', 'map_head.3.bias'):
                values[name] = value
        values['map_head.3.weight'] = parent.map_head[-1].weight[1:36]
        values['map_head.3.bias'] = parent.map_head[-1].bias[1:36]
        model.load_state_dict(values, strict=True)
        return model.train(parent.training)

    def step(self, state):
        hidden = self.map_head[:-1](self.map_features(state))
        raw = self.map_head[-1](hidden)
        target, weight = raw[..., :15].sigmoid(), raw[..., 15:30].sigmoid()
        gates = (1. - weight) * state[..., 1:16] + weight * target
        concentrations = state[..., 16:] * raw[..., 30:35].exp()
        voltage_logits = self.voltage_head(hidden).double()
        lower, upper = self.voltage_bounds.double().unbind()
        position = (state[..., :1].double() - lower) / (upper - lower)
        voltage_target = voltage_logits[..., :1].sigmoid()
        voltage_weight = -torch.expm1(-self.step_ms * F.softplus(voltage_logits[..., 1:2]))
        voltage = (lower + (upper - lower) * (
            (1. - voltage_weight) * position + voltage_weight * voltage_target)).to(state.dtype)
        following = torch.cat((voltage, gates, concentrations), -1)
        return following, self.field(following)

    def config(self):
        return {**super().config(), 'voltage_bounds': self.voltage_bounds.detach().cpu().tolist(),
                'voltage_update': 'F64 interval convex NN target and exponential mixing',
                'voltage_head_default_initialization': 'zero weights; target_logit0; mixing_weight0.1'}


class RelaxationConcentrationJointStateMapStudent(ConvexVoltageJointStateMapStudent):
    """Pure NN concentration relaxation, preserving the parent's V/gate rules.

    Finite nonnegative inputs and finite targets give a convex concentration
    update in real arithmetic. Native outputs may reach zero or overflow;
    this supplies neither a numerical floor nor physiological upper bounds.
    """
    model_type = 'relaxation_concentration_joint_state_map_student_v1'

    def __init__(self, initializer, width=64, graph_layers=2, freeze_initializer=False,
                 voltage_min=-120., voltage_max=80.):
        super().__init__(initializer, width, graph_layers, freeze_initializer,
                         voltage_min, voltage_max)
        previous = self.map_head[-1]
        self.map_head[-1] = nn.Linear(width, 30).to(previous.weight)
        self.concentration_head = nn.Linear(width, 10).to(previous.weight)
        with torch.no_grad():
            self.map_head[-1].weight.copy_(previous.weight[:30])
            self.map_head[-1].bias.copy_(previous.bias[:30])
            self.concentration_head.weight.zero_()
            self.concentration_head.bias[:5].fill_(math.log(math.expm1(1.)))
            self.concentration_head.bias[5:].fill_(math.log(math.expm1(-math.log1p(-.1) / self.step_ms)))

    @classmethod
    def from_parent(cls, parent):
        """Copy shared/V/gate tensors independently; the concentration head is fresh."""
        from types import SimpleNamespace

        names = ('node_count', 'coords', 'adjacency', 'field_minimum', 'field_scale',
                 'q_scale', 'concentration_scale', 'q_initial_head')
        initializer = SimpleNamespace(**{name: getattr(parent, name) for name in names},
            encoder=parent.history_encoder, config=lambda: copy.deepcopy(parent.initializer_config))
        model = cls(initializer, parent.width, len(parent.graph_layers), parent.freeze_initializer,
                    *parent.voltage_bounds.detach().cpu().tolist())
        values = model.state_dict()
        for name, value in parent.state_dict().items():
            if name not in ('map_head.3.weight', 'map_head.3.bias'):
                values[name] = value
        values['map_head.3.weight'] = parent.map_head[-1].weight[:30]
        values['map_head.3.bias'] = parent.map_head[-1].bias[:30]
        model.load_state_dict(values, strict=True)
        parameters = dict(model.named_parameters())
        for name, parameter in parent.named_parameters():
            parameters[name].requires_grad_(parameter.requires_grad)
        return model.train(parent.training)

    def step(self, state):
        hidden = self.map_head[:-1](self.map_features(state))
        raw = self.map_head[-1](hidden)
        target, weight = raw[..., :15].sigmoid(), raw[..., 15:30].sigmoid()
        gates = (1. - weight) * state[..., 1:16] + weight * target
        concentration_logits = self.concentration_head(hidden).double()
        concentration_target = self.state_scale[16:].double() * F.softplus(concentration_logits[..., :5])
        concentration_weight = -torch.expm1(-self.step_ms * F.softplus(concentration_logits[..., 5:]))
        concentrations = ((1. - concentration_weight) * state[..., 16:].double()
                          + concentration_weight * concentration_target).to(state.dtype)
        voltage_logits = self.voltage_head(hidden).double()
        lower, upper = self.voltage_bounds.double().unbind()
        position = (state[..., :1].double() - lower) / (upper - lower)
        voltage_target = voltage_logits[..., :1].sigmoid()
        voltage_weight = -torch.expm1(-self.step_ms * F.softplus(voltage_logits[..., 1:2]))
        voltage = (lower + (upper - lower) * (
            (1. - voltage_weight) * position + voltage_weight * voltage_target)).to(state.dtype)
        following = torch.cat((voltage, gates, concentrations), -1)
        return following, self.field(following)

    def config(self):
        return {**super().config(),
                'concentration_update': 'F64 positive learned target and exponential relaxation weight',
                'concentration_target_scales': self.state_scale[16:].detach().cpu().tolist(),
                'concentration_head_default_initialization': 'zero weights; target_softplus1; mixing_weight0.1'}


def load_physical_state_student(path, device='cuda'):
    from configs.data_loader import Scaler

    saved = torch.load(path, map_location='cpu', weights_only=False)
    model_config, state = saved['model_config'], saved['model_state_dict']
    if model_config.get('model_type') in (JointStateMapStudent.model_type,
                                        ConvexVoltageJointStateMapStudent.model_type,
                                        RelaxationConcentrationJointStateMapStudent.model_type):
        from models.AR.ar_ode import ReferenceOperator
        initialization = model_config['initializer_config']
        encoder = ReferenceOperator(**{key: value for key, value in initialization['encoder_config'].items()
                                      if key != 'model_type'}).to(dtype=state['field_scale'].dtype)
        initializer = ARPhysicalStateStudent(encoder, state['coords'], state['adjacency'],
                                            calcium_floor=initialization['calcium_floor'])
        if model_config['model_type'] == RelaxationConcentrationJointStateMapStudent.model_type:
            model = RelaxationConcentrationJointStateMapStudent(initializer, model_config['width'],
                model_config['graph_layers'], model_config['freeze_initializer'],
                *model_config['voltage_bounds']).to(device)
        elif model_config['model_type'] == ConvexVoltageJointStateMapStudent.model_type:
            model = ConvexVoltageJointStateMapStudent(initializer, model_config['width'],
                model_config['graph_layers'], model_config['freeze_initializer'],
                *model_config['voltage_bounds']).to(device)
        else:
            model = JointStateMapStudent(initializer, model_config['width'], model_config['graph_layers'],
                                         model_config['freeze_initializer']).to(device)
    elif model_config.get('model_type') == ARPhysicalStateStudent.model_type:
        from models.AR.ar_ode import ReferenceOperator
        config = {key: value for key, value in model_config['encoder_config'].items() if key != 'model_type'}
        encoder = ReferenceOperator(**config).to(dtype=state['field_scale'].dtype)
        model = ARPhysicalStateStudent(encoder, state['coords'], state['adjacency'],
                                       calcium_floor=model_config['calcium_floor']).to(device)
    else:
        from models.Pure_ODE.pure_ode import PureGraphODE
        config = {key: value for key, value in model_config['encoder_config'].items() if key != 'model_type'}
        encoder = PureGraphODE(**config).to(dtype=state['field_scale'].dtype)
        model = PhysicalStateStudent(encoder, state['coords'], state['adjacency'],
                                     voltage_update=model_config.get('voltage_update', 'linear')).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval(), Scaler.from_state_dict(saved['normalization']), saved
