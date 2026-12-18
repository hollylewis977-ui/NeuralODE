# 学生模型 StatefulStudent：一次前向跨 10 ms、输出 5 帧，并带出完整状态，可以接着往后算。
"""Learned 10 ms transitions carrying complete local and optional regional state."""

import copy

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from models.common.graph_ode import graph_mean


class StatefulStudent(nn.Module):
    model_type = 'stateful_macro10_student_v1'

    def __init__(self, teacher, coords, adjacency, freeze_encoder=False):
        super().__init__()
        self.freeze_encoder = freeze_encoder
        self.encoder = copy.deepcopy(teacher).requires_grad_(not freeze_encoder)
        self.node_count, self.width = teacher.node_count, teacher.width
        self.memory_mode = teacher.memory_mode
        for name in ('state_encoder', 'graph_layers', 'field_head', 'hidden_head'):
            getattr(self.encoder, name).requires_grad_(False)
        self.register_buffer('coords', coords.detach().clone())
        self.register_buffer('adjacency', adjacency.detach().coalesce().clone())
        self.register_buffer('offsets', torch.arange(2., 11., 2., device=coords.device,
                                                     dtype=teacher.field_rate_scale.dtype))
        self.state_encoder = copy.deepcopy(teacher.state_encoder).requires_grad_(True)
        self.graph_layers = copy.deepcopy(teacher.graph_layers).requires_grad_(True)
        self.field_head = copy.deepcopy(teacher.field_head).requires_grad_(True)
        old = self.field_head[-1]
        self.field_head[-1] = nn.Linear(old.in_features, 5 * old.out_features,
                                        device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            self.field_head[-1].weight.copy_(old.weight.repeat(5, 1))
            self.field_head[-1].bias.copy_(old.bias.repeat(5))
        self.hidden_head = copy.deepcopy(teacher.hidden_head).requires_grad_(True)
        if self.memory_mode != 'none':
            self.encoder.context_to_local.requires_grad_(False)
            self.context_to_local = copy.deepcopy(teacher.context_to_local).requires_grad_(True)
            inputs = teacher.width + teacher.memory_dim + 4
            self.memory_head = nn.Sequential(nn.LayerNorm(inputs), nn.Linear(inputs, teacher.width),
                                             nn.SiLU(), nn.Linear(teacher.width, teacher.memory_dim)).to(old.weight)
            nn.init.zeros_(self.memory_head[-1].weight)
            nn.init.zeros_(self.memory_head[-1].bias)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.train(mode and not self.freeze_encoder)
        return self

    def initial_state(self, history):
        return self.encoder.initial_state(history)

    def step(self, state):
        field, local = self.encoder.field(state), state[:, :self.node_count, 2:]
        effective = local
        if self.memory_mode != 'none':
            memory = self.encoder.global_state(state)
            effective = local + self.encoder.context_gain * self.context_to_local(memory).tanh()[:, self.encoder.region_index]
        neighbor = graph_mean(field, self.adjacency)
        features = self.state_encoder(torch.cat((field, effective, neighbor, neighbor - field,
                                                self.coords[None].expand(field.shape[0], -1, -1)), -1))
        for layer in self.graph_layers:
            features = layer(features, self.adjacency)
        increments = self.field_head(features).reshape(field.shape[0], self.node_count, 5, 2).tanh()
        fields = field[:, :, None] + increments * self.offsets[None, None, :, None] * self.encoder.field_rate_scale
        next_local = local + 10 * self.encoder.hidden_rate_scale * self.hidden_head(features).tanh()
        fine = torch.cat((fields[:, :, -1], next_local), -1)
        next_state = fine
        if self.memory_mode != 'none':
            region_inputs = torch.cat((memory, self.encoder.pool(field), self.encoder.pool(local),
                                       self.encoder.region_coords[None].expand(field.shape[0], -1, -1)), -1)
            next_memory = memory + .5 * self.memory_head(region_inputs).tanh()
            next_state = self.encoder.pack(fine, next_memory)
        return next_state, fields.permute(0, 2, 1, 3)

    def rollout_state(self, state, macro_steps, checkpoint_steps=False):
        """Return the complete state at a 10 ms boundary and all intervening 2 ms fields."""
        fields = []
        for _ in range(macro_steps):
            if checkpoint_steps and self.training and torch.is_grad_enabled():
                state, block = checkpoint(self.step, state, use_reentrant=False)
            else:
                state, block = self.step(state)
            fields.append(block)
        return state, torch.cat(fields, dim=1)

    def rollout(self, history, coords, adjacency, steps, checkpoint_steps=False):
        """Field-only compatibility wrapper; resumable states belong to macro boundaries."""
        _, fields = self.rollout_state(self.initial_state(history), (steps + 4) // 5, checkpoint_steps)
        return fields[:, :steps]

    def forward(self, history, steps=750):
        return self.rollout(history, self.coords, self.adjacency, steps)

    def config(self):
        return {'model_type': self.model_type, 'teacher_config': self.encoder.config(),
                'freeze_encoder': self.freeze_encoder}


def load_stateful_student(path, device='cuda'):
    from configs.data_loader import Scaler
    from models.common.trainer import build_model

    saved = torch.load(path, map_location='cpu', weights_only=False)
    config, state = saved['model_config'], saved['model_state_dict']
    template = build_model(config['teacher_config'])
    model = StatefulStudent(template, state['coords'], state['adjacency'], config['freeze_encoder']).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval(), Scaler.from_state_dict(saved['normalization']), saved
