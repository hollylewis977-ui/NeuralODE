# 早期的学生模型：固定 750 帧的 TrajectoryStudent 和几种低秩隐空间流模型（只有 forecast_student 为兼容旧权重还在用）。
import copy

import torch
from torch import nn
from models.common.graph_ode import graph_mean


class TrajectoryStudent(nn.Module):
    def __init__(self, teacher, coords, adjacency, time_basis, history_basis):
        super().__init__()
        self.rank = time_basis.shape[1]
        self.node_count = teacher.node_count
        for name in ('region_index', 'counts', 'region_coords'):
            self.register_buffer(name, getattr(teacher, name).detach().clone())
        self.register_buffer('coords', coords.clone())
        self.register_buffer('adjacency', adjacency.to_sparse_csr())
        self.register_buffer('time_basis', time_basis.clone())
        self.register_buffer('history_basis', history_basis.clone())
        self.history_net = nn.Sequential(nn.Linear(96, 128), nn.SiLU(), nn.Linear(128, 64), nn.Tanh())
        self.memory_net = nn.Sequential(nn.Linear(164, 32), nn.Tanh(), nn.Linear(32, 24), nn.Tanh())
        with torch.no_grad():
            self.memory_net[0].weight.zero_()
            self.memory_net[0].weight[:, :68].copy_(teacher.drive_net[0].weight)
            self.memory_net[0].bias.copy_(teacher.drive_net[0].bias)
            self.memory_net[2].load_state_dict(teacher.drive_net[2].state_dict())
        self.context_to_local = copy.deepcopy(teacher.context_to_local)
        self.state_encoder = copy.deepcopy(teacher.state_encoder)
        self.graph_layers = copy.deepcopy(teacher.graph_layers)
        self.coarse_input = nn.Linear(188, 64)
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0., batch_first=True, norm_first=True)
        self.coarse = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.coarse_output = nn.Linear(64, 64)
        nn.init.zeros_(self.coarse_output.weight)
        nn.init.zeros_(self.coarse_output.bias)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 2 * self.rank))
        nn.init.normal_(self.head[-1].weight, std=.001)
        nn.init.zeros_(self.head[-1].bias)

    def pool(self, value):
        result = value.new_zeros(self.counts.numel(), value.shape[-1])
        return result.index_add(0, self.region_index, value) / self.counts[:, None]

    def history_features(self, history):
        values = history[0].permute(1, 2, 0)
        low = (values @ self.history_basis).flatten(1)
        tail = values[:, :, -16:].flatten(1)
        return torch.cat((low, tail), dim=-1), history[0, -1]

    def coefficients(self, features, field):
        local = self.history_net(features)
        pooled_field, pooled_local = self.pool(field), self.pool(local)
        pooled_history = self.pool(features)
        memory = self.memory_net(torch.cat((pooled_field, pooled_local, self.region_coords, pooled_history), -1))
        effective = local + .25 * self.context_to_local(memory).tanh()[self.region_index]
        neighbor = graph_mean(field[None], self.adjacency)[0]
        fine = self.state_encoder(torch.cat((field, effective, neighbor, neighbor - field, self.coords), -1))
        for layer in self.graph_layers:
            fine = layer(fine[None], self.adjacency)[0]
        coarse = self.coarse_input(torch.cat((pooled_field, pooled_local, self.region_coords, pooled_history, memory), -1))
        global_features = self.coarse(coarse[None])[0]
        fine = fine + self.coarse_output(global_features)[self.region_index]
        return self.head(fine).reshape(self.node_count, 2, self.rank), local, memory

    def decode(self, coefficients, field):
        future = coefficients.flatten(0, 1) @ self.time_basis.T
        return future.reshape(self.node_count, 2, 750).permute(2, 0, 1)[None] + field[None, None]

    def forward(self, history):
        features, field = self.history_features(history)
        return self.decode(self.coefficients(features, field)[0], field)


def load_student(path, device='cuda'):
    from configs.data_loader import Scaler
    from models.common.trainer import build_model

    saved = torch.load(path, map_location='cpu', weights_only=False)
    state = saved['state_dict']
    template = build_model(saved['teacher_config'])
    model = TrajectoryStudent(template, state['coords'], state['adjacency'], state['time_basis'], state['history_basis'])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), Scaler.from_state_dict(saved['normalization']), saved


class HostTrajectoryForecast:
    def __init__(self, model, history_cpu):
        torch.set_float32_matmul_precision('highest')
        self.model = model.eval()
        self.pinned_input = torch.empty_like(history_cpu, pin_memory=True)
        self.device_input = history_cpu.cuda()
        with torch.inference_mode():
            prediction = self.model(self.device_input)
            reserve = [torch.empty_like(prediction, device='cpu', pin_memory=True) for _ in range(4)]
        torch.cuda.synchronize()
        del reserve

    @torch.inference_mode()
    def __call__(self, history_cpu):
        self.pinned_input.copy_(history_cpu)
        self.device_input.copy_(self.pinned_input, non_blocking=True)
        prediction = self.model(self.device_input)
        output = torch.empty_like(prediction, device='cpu', pin_memory=True)
        output.copy_(prediction, non_blocking=True)
        torch.cuda.synchronize()
        return output


class StableLatentFlow(nn.Module):
    """Learned damped rotations, with physical anchors and a resumable latent state.

    Theta is radians per step_ms; masked softplus(raw_decay) is damping per step.
    A fixed subset has zero damping and permits persistent latent oscillations.
    Nonnegative durations do not increase hidden norms in exact arithmetic.
    Neither a fixed time basis nor a maximum forecast duration is stored.
    Angle, damping and rotation intermediates use float64 before returning the
    hidden dtype; parameters/readout/spatial decoding retain their native dtype.
    This reduces numerical composition error, without a physical-accuracy claim.
    """
    model_type = 'stable_latent_flow_v1'

    def __init__(self, spatial_basis, reference_fields, normalization, pairs=512,
                 step_ms=2., correction_tau_ms=100., persistent_pairs=None):
        super().__init__()
        from configs.data_loader import Scaler
        self.pairs, self.step_ms = int(pairs), float(step_ms)
        self.persistent_pairs = self.pairs // 4 if persistent_pairs is None else int(persistent_pairs)
        self.correction_tau_ms = float(correction_tau_ms)
        self.node_count, self.rank = reference_fields.shape[1], spatial_basis.shape[1]
        self.normalization = dict(normalization)
        self.register_buffer('spatial_basis', spatial_basis.detach().clone())
        self.register_buffer('reference_fields', reference_fields.detach().clone())
        scaler = Scaler.from_state_dict(normalization)
        self.register_buffer('field_minimum', torch.from_numpy(scaler.minimum.copy()).to(spatial_basis))
        self.register_buffer('field_scale', torch.from_numpy(scaler.scale.copy()).to(spatial_basis))
        self.register_buffer('metric_ranges', spatial_basis.new_tensor([150., .0012]))
        mask = spatial_basis.new_ones(pairs)
        mask[:self.persistent_pairs] = 0.
        self.register_buffer('damping_mask', mask)
        self.theta = nn.Parameter(spatial_basis.new_empty(pairs).uniform_(-torch.pi, torch.pi))
        self.raw_decay = nn.Parameter(spatial_basis.new_full((pairs,), -7.))
        self.prototypes = nn.Parameter(spatial_basis.new_empty(reference_fields.shape[0], pairs, 2).normal_())
        self.readout = nn.Parameter(spatial_basis.new_empty(self.rank, 2 * pairs).normal_(std=(2 * pairs) ** -.5))

    def config(self):
        return {'model_type': self.model_type, 'pairs': self.pairs, 'step_ms': self.step_ms,
                'correction_tau_ms': self.correction_tau_ms, 'persistent_pairs': self.persistent_pairs}

    def _offsets(self, steps, step_ms):
        step = self.step_ms if step_ms is None else float(step_ms)
        return torch.arange(1, steps + 1, device=self.theta.device, dtype=self.theta.dtype) * step

    def _evolve_hidden(self, hidden, duration_ms):
        duration = torch.as_tensor(duration_ms, device=hidden.device, dtype=torch.float64) / self.step_ms
        angle = self.theta.double() * duration
        damping = torch.exp(-self.damping_rates() * duration)
        cosine, sine = angle.cos(), angle.sin()
        x, y = hidden.double().unbind(-1)
        return torch.stack((damping * (cosine * x - sine * y),
                            damping * (sine * x + cosine * y)), dim=-1).to(dtype=hidden.dtype)

    def damping_rates(self):
        """F64 intermediate rates; masked modes are exactly undamped."""
        return nn.functional.softplus(self.raw_decay.double()) * self.damping_mask.double()

    def _latent(self, hidden, initial_hidden):
        return (hidden - initial_hidden).flatten(-2) @ self.readout.T

    def latent_trajectory(self, indices, steps, step_ms=None):
        """Prototype trajectories for raw-projection supervision; all times are learned flow."""
        indices = torch.as_tensor(indices, device=self.prototypes.device, dtype=torch.long).reshape(-1)
        initial = self.prototypes.index_select(0, indices)
        hidden = self._evolve_hidden(initial[:, None], self._offsets(steps, step_ms)[None, :, None])
        return self._latent(hidden, initial[:, None])

    def forward(self, indices, steps):
        return self.latent_trajectory(indices, steps)

    def initialize_from_weights(self, indices, weights, observed500):
        """Indices/weights are [batch,neighbours]; supplied weights sum to one.

        Fields are physical mV/mM. State contains hidden, initial hidden,
        reference anchor, observed anchor and current decaying correction.
        """
        indices = torch.as_tensor(indices, device=self.prototypes.device, dtype=torch.long)
        indices = indices.reshape(-1, indices.shape[-1])
        weights = torch.as_tensor(weights, device=self.prototypes.device, dtype=self.prototypes.dtype).reshape_as(indices)
        hidden = (self.prototypes[indices] * weights[..., None, None]).sum(1)
        reference = (self.reference_fields[indices].to(hidden) * weights[..., None, None]).sum(1)
        observed = torch.as_tensor(observed500, device=hidden.device, dtype=hidden.dtype).reshape(-1, self.node_count, 2)
        return hidden, hidden.clone(), reference, observed, observed - reference

    def advance_state(self, state, steps, step_ms=None):
        """Carry the complete state over any nonnegative number of output steps."""
        hidden, initial, reference, observed, correction = state
        if steps == 0:
            return state, hidden.new_empty(hidden.shape[0], 0, self.rank)
        offsets = self._offsets(steps, step_ms)
        future = self._evolve_hidden(hidden[:, None], offsets[None, :, None])
        following = (future[:, -1], initial, reference, observed,
                     correction * torch.exp(-offsets[-1] / self.correction_tau_ms))
        return following, self._latent(future, initial[:, None])

    def decode_state(self, state):
        hidden, initial, reference, observed, correction = state
        increment = (self._latent(hidden, initial) @ self.spatial_basis.T).reshape(-1, self.node_count, 2)
        return observed + increment * self.metric_ranges + (correction - (observed - reference))

    def decode_latents(self, start_state, latents, step_ms=None):
        _, _, reference, observed, correction = start_state
        increment = (latents @ self.spatial_basis.T).reshape(*latents.shape[:2], self.node_count, 2)
        decay = torch.exp(-self._offsets(latents.shape[1], step_ms) / self.correction_tau_ms)
        current_correction = correction[:, None] * decay[None, :, None, None]
        return observed[:, None] + increment * self.metric_ranges + (current_correction - (observed - reference)[:, None])

    def normalized_fields(self, physical_fields):
        return (physical_fields - self.field_minimum) / self.field_scale

    def rollout_state(self, state, steps, step_ms=None):
        following, latents = self.advance_state(state, steps, step_ms)
        return following, self.decode_latents(state, latents, step_ms)

    def checkpoint_payload(self):
        return {'format_version': self.model_type, 'model_type': self.model_type,
                'model_config': self.config(), 'model_state_dict': self.state_dict(),
                'normalization': dict(self.normalization)}


class CaseCoefficientFlow(StableLatentFlow):
    """A learned shared clock with case-dependent spatial mode coefficients.

    Coefficients are learned parameters, not stored trajectories. The complete
    state carries the mixed coefficients and anchors across arbitrary windows.
    Clock evolution and coefficient contraction use F64; spatial decoding keeps
    its native dtype. This numerical policy does not certify future accuracy.
    """
    model_type = 'case_coefficient_flow_v1'

    def __init__(self, spatial_basis, reference_fields, normalization, pairs=512,
                 step_ms=2., correction_tau_ms=100., persistent_pairs=None):
        nn.Module.__init__(self)
        from configs.data_loader import Scaler
        self.pairs, self.step_ms = int(pairs), float(step_ms)
        self.persistent_pairs = self.pairs // 4 if persistent_pairs is None else int(persistent_pairs)
        self.correction_tau_ms = float(correction_tau_ms)
        self.node_count, self.rank = reference_fields.shape[1], spatial_basis.shape[1]
        self.normalization = dict(normalization)
        self.register_buffer('spatial_basis', spatial_basis.detach().clone())
        self.register_buffer('reference_fields', reference_fields.detach().clone())
        scaler = Scaler.from_state_dict(normalization)
        self.register_buffer('field_minimum', torch.from_numpy(scaler.minimum.copy()).to(spatial_basis))
        self.register_buffer('field_scale', torch.from_numpy(scaler.scale.copy()).to(spatial_basis))
        self.register_buffer('metric_ranges', spatial_basis.new_tensor([150., .0012]))
        mask = spatial_basis.new_ones(pairs)
        mask[:self.persistent_pairs] = 0.
        self.register_buffer('damping_mask', mask)
        self.theta = nn.Parameter(spatial_basis.new_zeros(pairs), requires_grad=False)
        self.raw_decay = nn.Parameter(spatial_basis.new_full((pairs,), -7.), requires_grad=False)
        self.coefficients = nn.Parameter(spatial_basis.new_zeros(reference_fields.shape[0], 2 * pairs, self.rank))

    @classmethod
    def from_parent(cls, parent):
        """Embed the parent's real-valued expression without changing it."""
        model = cls(parent.spatial_basis, parent.reference_fields, parent.normalization,
                    **{key: value for key, value in parent.config().items() if key != 'model_type'})
        modes = parent.prototypes.double()
        readout = parent.readout.double().reshape(parent.rank, parent.pairs, 2).permute(1, 2, 0)
        x, y = modes[..., 0, None], modes[..., 1, None]
        cosine = x * readout[None, :, 0] + y * readout[None, :, 1]
        sine = -y * readout[None, :, 0] + x * readout[None, :, 1]
        with torch.no_grad():
            for name in ('theta', 'raw_decay', 'damping_mask', 'metric_ranges', 'field_minimum', 'field_scale'):
                getattr(model, name).copy_(getattr(parent, name))
            model.coefficients.copy_(torch.stack((cosine, sine), 2).flatten(1, 2))
        return model

    def _clock(self, batch):
        clock = self.theta.new_zeros(batch, self.pairs, 2, dtype=torch.float64)
        clock[..., 0] = 1.
        return clock

    def _coefficient_latent(self, clock, initial, coefficients):
        difference = (clock - initial).flatten(-2)
        return torch.einsum('b...d,bdk->b...k', difference, coefficients).to(self.spatial_basis.dtype)

    def latent_trajectory(self, indices, steps, step_ms=None):
        indices = torch.as_tensor(indices, device=self.coefficients.device, dtype=torch.long).reshape(-1)
        initial = self._clock(len(indices))
        future = self._evolve_hidden(initial[:, None], self._offsets(steps, step_ms)[None, :, None])
        return self._coefficient_latent(future, initial[:, None], self.coefficients[indices].double())

    def initialize_from_weights(self, indices, weights, observed500):
        indices = torch.as_tensor(indices, device=self.coefficients.device, dtype=torch.long)
        indices = indices.reshape(-1, indices.shape[-1])
        weights = torch.as_tensor(weights, device=indices.device, dtype=self.spatial_basis.dtype).reshape_as(indices)
        coefficients = (self.coefficients[indices].double() * weights.double()[..., None, None]).sum(1)
        reference = (self.reference_fields[indices] * weights[..., None, None]).sum(1)
        observed = torch.as_tensor(observed500, device=indices.device, dtype=self.spatial_basis.dtype).reshape(-1, self.node_count, 2)
        clock = self._clock(len(indices))
        return clock, clock.clone(), coefficients, reference, observed, observed - reference

    def advance_state(self, state, steps, step_ms=None):
        clock, initial, coefficients, reference, observed, correction = state
        if steps == 0:
            return state, self.spatial_basis.new_empty(clock.shape[0], 0, self.rank)
        offsets = self._offsets(steps, step_ms)
        future = self._evolve_hidden(clock[:, None], offsets[None, :, None])
        following = (future[:, -1], initial, coefficients, reference, observed,
                     correction * torch.exp(-offsets[-1] / self.correction_tau_ms))
        return following, self._coefficient_latent(future, initial[:, None], coefficients)

    def decode_state(self, state):
        clock, initial, coefficients, reference, observed, correction = state
        latent = self._coefficient_latent(clock, initial, coefficients)
        increment = (latent @ self.spatial_basis.T).reshape(-1, self.node_count, 2)
        return observed + increment * self.metric_ranges + (correction - (observed - reference))

    def decode_latents(self, start_state, latents, step_ms=None):
        clock, initial, _, reference, observed, correction = start_state
        return StableLatentFlow.decode_latents(self, (clock, initial, reference, observed, correction), latents, step_ms)


class BoundedCaseCoefficientFlow(CaseCoefficientFlow):
    """A fresh logit-coordinate coefficient model with physical anchor output.

    The six-state reference is a F64 logit anchor, while observed retains its
    native physical value for exact zero-increment decoding. Corrections and
    coefficient increments are dimensionless logits, never metric-scaled fields.
    Inputs must lie strictly inside the declared physical box; training-domain
    admission belongs to the experiment driver, without clipping in this model.
    """
    model_type = 'bounded_case_coefficient_flow_v1'

    def __init__(self, spatial_basis, reference_fields, normalization, pairs=512,
                 step_ms=2., correction_tau_ms=100., persistent_pairs=None,
                 field_bounds=((-120., 80.), (0., .01))):
        super().__init__(spatial_basis, reference_fields, normalization, pairs,
                         step_ms, correction_tau_ms, persistent_pairs)
        self.register_buffer('field_bounds', torch.tensor(field_bounds,
                             device=spatial_basis.device, dtype=torch.float64))

    @classmethod
    def from_parent(cls, parent):
        """Reuse the clock/basis/physical anchors; all logit coefficients are zero."""
        model = cls(parent.spatial_basis, parent.reference_fields, parent.normalization,
                    **{key: value for key, value in parent.config().items() if key != 'model_type'})
        with torch.no_grad():
            for name in ('theta', 'raw_decay', 'damping_mask', 'metric_ranges',
                         'field_minimum', 'field_scale'):
                getattr(model, name).copy_(getattr(parent, name))
        return model.train(parent.training)

    def config(self):
        return {**super().config(), 'field_bounds': self.field_bounds.detach().cpu().tolist()}

    def _offsets(self, steps, step_ms):
        step = self.step_ms if step_ms is None else float(step_ms)
        return torch.arange(1, steps + 1, device=self.theta.device, dtype=torch.float64) * step

    def field_logits(self, physical):
        lower, upper = self.field_bounds.double().unbind(-1)
        position = (physical.double() - lower) / (upper - lower)
        return position.log() - torch.log1p(-position)

    def field_link(self, observed, logit_increment):
        """Anchored logistic update, avoiding overflow and a sigmoid offset bias."""
        lower, upper = self.field_bounds.double().unbind(-1)
        anchor = observed.double()
        logit_increment = logit_increment.double()
        position = (anchor - lower) / (upper - lower)
        positive = logit_increment >= 0
        exponent = torch.where(positive, -logit_increment, logit_increment)
        remainder = torch.where(positive, position, 1. - position)
        exponential = exponent.exp()
        weight = remainder * (-torch.expm1(exponent)) / (
            remainder + (1. - remainder) * exponential)
        endpoint = torch.where(positive, upper, lower)
        return ((1. - weight) * anchor + weight * endpoint).to(observed.dtype)

    def initialize_from_weights(self, indices, weights, observed500):
        clock, initial, coefficients, reference, observed, _ = super().initialize_from_weights(
            indices, weights, observed500)
        reference_logits = self.field_logits(reference)
        correction = self.field_logits(observed) - reference_logits
        return clock, initial, coefficients, reference_logits, observed, correction

    def decode_state(self, state):
        clock, initial, coefficients, reference_logits, observed, correction = state
        latent = self._coefficient_latent(clock, initial, coefficients)
        increment = (latent @ self.spatial_basis.T).reshape(-1, self.node_count, 2).double()
        delta = increment + (correction - (self.field_logits(observed) - reference_logits))
        return self.field_link(observed, delta)

    def decode_latents(self, start_state, latents, step_ms=None):
        _, _, _, reference_logits, observed, correction = start_state
        increment = (latents @ self.spatial_basis.T).reshape(
            *latents.shape[:2], self.node_count, 2).double()
        decay = torch.exp(-self._offsets(latents.shape[1], step_ms) / self.correction_tau_ms)
        current = correction[:, None] * decay[None, :, None, None]
        delta = increment + (current - (self.field_logits(observed) - reference_logits)[:, None])
        return self.field_link(observed[:, None], delta)


class SoftIntervalCaseCoefficientFlow(CaseCoefficientFlow):
    """Physical-coordinate CaseC with a smooth interval link and exact native anchor.

    The six-state reference stores its F64 inverse-link value; the observation
    stays native physical data and the decaying correction has physical units.
    Coefficients retain the parent's physical-coordinate convention. The link
    changes predictions, even when every coefficient is copied unchanged.
    """
    model_type = 'soft_interval_case_coefficient_flow_v1'

    def __init__(self, spatial_basis, reference_fields, normalization, pairs=512,
                 step_ms=2., correction_tau_ms=100., persistent_pairs=None,
                 field_bounds=((-120., 80.), (0., .01)), sharpness=50.):
        super().__init__(spatial_basis, reference_fields, normalization, pairs,
                         step_ms, correction_tau_ms, persistent_pairs)
        self.sharpness = float(sharpness)
        self.register_buffer('field_bounds', torch.tensor(field_bounds,
                             device=spatial_basis.device, dtype=torch.float64))
        self.register_buffer('link_tau', self.field_bounds.new_tensor([150., .0012]) / self.sharpness)

    @classmethod
    def from_parent(cls, parent):
        """Copy the old physical C as an initial value, without prediction parity."""
        model = cls(parent.spatial_basis, parent.reference_fields, parent.normalization,
                    **{key: value for key, value in parent.config().items() if key != 'model_type'})
        values = model.state_dict()
        values.update(parent.state_dict())
        model.load_state_dict(values, strict=True)
        parameters = dict(model.named_parameters())
        for name, parameter in parent.named_parameters():
            parameters[name].requires_grad_(parameter.requires_grad)
        return model.train(parent.training)

    def config(self):
        return {**super().config(), 'field_bounds': self.field_bounds.detach().cpu().tolist(),
                'sharpness': self.sharpness}

    def _offsets(self, steps, step_ms):
        step = self.step_ms if step_ms is None else float(step_ms)
        return torch.arange(1, steps + 1, device=self.theta.device, dtype=torch.float64) * step

    def field_transform(self, unconstrained):
        lower, upper = self.field_bounds.double().unbind(-1)
        tau = self.link_tau.double()
        k = (upper - lower) / tau
        z = (unconstrained.double() - lower) / tau
        reflected = z >= k / 2.
        s = torch.where(reflected, k - z, z)
        distance = tau * torch.log1p(
            (-torch.expm1(-k)) * s.exp() / (1. + (s - k).exp()))
        return torch.where(reflected, upper - distance, lower + distance)

    def field_inverse(self, physical):
        lower, upper = self.field_bounds.double().unbind(-1)
        tau = self.link_tau.double()
        y = (physical.double() - lower) / tau
        k = (upper - lower) / tau
        return lower + tau * (y + torch.log(-torch.expm1(-y))
                              - torch.log(-torch.expm1(y - k)))

    def field_link(self, observed, physical_increment):
        lower, upper = self.field_bounds.double().unbind(-1)
        inverse = self.field_inverse(observed)
        anchor = self.field_transform(inverse)
        projected = self.field_transform(inverse + physical_increment.double())
        positive = physical_increment >= 0
        weight = torch.where(positive, (projected - anchor) / (upper - anchor),
                             (anchor - projected) / (anchor - lower))
        endpoint = torch.where(positive, upper, lower)
        return ((1. - weight) * observed.double() + weight * endpoint).to(observed.dtype)

    def initialize_from_weights(self, indices, weights, observed500):
        clock, initial, coefficients, reference, observed, _ = super().initialize_from_weights(
            indices, weights, observed500)
        reference_inverse = self.field_inverse(reference)
        correction = self.field_inverse(observed) - reference_inverse
        return clock, initial, coefficients, reference_inverse, observed, correction

    def decode_state(self, state):
        clock, initial, coefficients, reference_inverse, observed, correction = state
        latent = self._coefficient_latent(clock, initial, coefficients)
        increment = (latent @ self.spatial_basis.T).reshape(-1, self.node_count, 2).double() * self.metric_ranges.double()
        delta = increment + (correction - (self.field_inverse(observed) - reference_inverse))
        return self.field_link(observed, delta)

    def decode_latents(self, start_state, latents, step_ms=None):
        _, _, _, reference_inverse, observed, correction = start_state
        increment = (latents @ self.spatial_basis.T).reshape(
            *latents.shape[:2], self.node_count, 2).double() * self.metric_ranges.double()
        decay = torch.exp(-self._offsets(latents.shape[1], step_ms) / self.correction_tau_ms)
        current = correction[:, None] * decay[None, :, None, None]
        delta = increment + (current - (self.field_inverse(observed) - reference_inverse)[:, None])
        return self.field_link(observed[:, None], delta)


def load_latent_flow(path, device='cuda'):
    """Restore only this model's own tensors; selector metadata may accompany them."""
    from configs.data_loader import Scaler
    saved = torch.load(path, map_location='cpu', weights_only=False)
    config, state = saved['model_config'], saved['model_state_dict']
    if config['model_type'] == SoftIntervalCaseCoefficientFlow.model_type:
        model_class = SoftIntervalCaseCoefficientFlow
    elif config['model_type'] == BoundedCaseCoefficientFlow.model_type:
        model_class = BoundedCaseCoefficientFlow
    else:
        model_class = CaseCoefficientFlow if config['model_type'] == CaseCoefficientFlow.model_type else StableLatentFlow
    model = model_class(state['spatial_basis'], state['reference_fields'], saved['normalization'],
                        **{key: value for key, value in config.items() if key != 'model_type'})
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), Scaler.from_state_dict(saved['normalization']), saved


class ResidualHiddenInitializer(nn.Module):
    """Observed-feature residual in fixed physical-Hessian coordinates.

    PCA statistics come from train histories only. The MLP has a zero output
    layer, and the fixed F64 factor maps its coordinates to a hidden residual.
    Transfer this module by device, preserving the factor's float64 dtype.
    """
    model_type = 'past_feature_residual_initializer_v1'

    def __init__(self, feature_mean, feature_scale, projection, metric_factor, width=128):
        super().__init__()
        self.width = int(width)
        for name, value in (('feature_mean', feature_mean), ('feature_scale', feature_scale),
                            ('projection', projection)):
            self.register_buffer(name, value.detach().clone())
        self.register_buffer('metric_factor', metric_factor.detach().double().clone())
        self.network = nn.Sequential(nn.Linear(projection.shape[1], self.width), nn.SiLU(),
                                     nn.Linear(self.width, metric_factor.shape[0])).to(feature_mean)
        with torch.no_grad():
            self.network[-1].weight.zero_()
            self.network[-1].bias.zero_()

    def pca_features(self, raw, encoded):
        features = torch.cat((raw, encoded), dim=-1).to(self.feature_mean)
        return (features * self.feature_scale - self.feature_mean) @ self.projection

    def output_coordinates(self, raw, encoded):
        return self.network(self.pca_features(raw, encoded))

    def forward(self, raw, encoded):
        coordinates = self.output_coordinates(raw, encoded).double()
        return torch.linalg.solve_triangular(self.metric_factor.T, coordinates[..., None],
                                             upper=True).squeeze(-1)

    def config(self):
        return {'model_type': self.model_type, 'width': self.width,
                'output_coordinates': 'fixed_H_cholesky_whitened', 'factor_dtype': 'float64'}

    def checkpoint_payload(self):
        return {'config': self.config(), 'state_dict': self.state_dict()}


def restore_residual_initializer(saved, device='cuda'):
    state = saved['state_dict']
    model = ResidualHiddenInitializer(state['feature_mean'], state['feature_scale'],
                                      state['projection'], state['metric_factor'], saved['config']['width'])
    model.load_state_dict(state, strict=True)
    return model.to(device)
