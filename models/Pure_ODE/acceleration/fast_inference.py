# 快速推理后端：把 Pure ODE 的右端写成融合核 FusedRHS，用 Heun 1 ms 积分，只推理不训练（主线不调用）。
import copy

import numpy as np
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from models.common.integrators import heun_step


@triton.jit
def _norm(x, weight, bias):
    k = tl.arange(0, 64)
    mean = tl.sum(x, 1) / 64
    centered = x - mean[:, None]
    variance = tl.sum(centered * centered, 1) / 64
    return centered * tl.rsqrt(variance[:, None] + 1e-5) * tl.load(weight + k)[None, :] + tl.load(bias + k)[None, :]


@triton.jit
def _linear64(x, weight, bias, PREC: tl.constexpr):
    k = tl.arange(0, 64)
    w = tl.load(weight + k[:, None] * 64 + k[None, :])
    return tl.dot(x, w, input_precision=PREC) + tl.load(bias + k)[None, :]


@triton.jit
def _graph_value(X, XN, Neighbors, EdgeWeights, WS, BS, WN, W0, B0, W1, B1,
                 N: tl.constexpr, B: tl.constexpr, PREC: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, 64)
    x = tl.load(X + rows[:, None] * 64 + k[None, :], rows[:, None] < N, 0)
    xn = tl.load(XN + rows[:, None] * 64 + k[None, :], rows[:, None] < N, 0)
    neighbor = tl.full((B, 64), 0, tl.float32)
    for edge in tl.static_range(7):
        j = tl.load(Neighbors + rows * 7 + edge, rows < N, 0)
        rate = tl.load(EdgeWeights + rows * 7 + edge, rows < N, 0)
        neighbor += tl.load(XN + j[:, None] * 64 + k[None, :], rows[:, None] < N, 0) * rate[:, None]
    own = _linear64(xn, WS, BS, PREC)
    wn = tl.load(WN + k[:, None] * 64 + k[None, :])
    value = own + tl.dot(neighbor, wn, input_precision=PREC)
    value = value * tl.sigmoid(value)
    value = _linear64(value, W0, B0, PREC)
    value = value * tl.sigmoid(value)
    return x + _linear64(value, W1, B1, PREC)


@triton.jit
def _encode(State, Context, Labels, Coords, Neighbors, EdgeWeights, W0, B0, W1, B1,
            NormW, NormB, X, XN, N: tl.constexpr, B: tl.constexpr, PREC: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    f = tl.arange(0, 128)
    k = tl.arange(0, 64)
    v = tl.load(State + rows * 66, rows < N, 0)
    c = tl.load(State + rows * 66 + 1, rows < N, 0)
    nv = tl.full((B,), 0, tl.float32)
    nc = tl.full((B,), 0, tl.float32)
    for edge in tl.static_range(7):
        j = tl.load(Neighbors + rows * 7 + edge, rows < N, 0)
        rate = tl.load(EdgeWeights + rows * 7 + edge, rows < N, 0)
        nv += tl.load(State + j * 66, rows < N, 0) * rate
        nc += tl.load(State + j * 66 + 1, rows < N, 0) * rate
    labels = tl.load(Labels + rows, rows < N, 0)
    value = tl.load(State + rows[:, None] * 66 + f[None, :],
                    (rows[:, None] < N) & (f[None, :] < 66), 0)
    context = tl.load(Context + labels[:, None] * 64 + (f[None, :] - 2),
                      (rows[:, None] < N) & (f[None, :] >= 2) & (f[None, :] < 66), 0)
    value += context
    xx = tl.load(Coords + rows * 2, rows < N, 0)
    yy = tl.load(Coords + rows * 2 + 1, rows < N, 0)
    value = tl.where(f[None, :] == 66, nv[:, None], value)
    value = tl.where(f[None, :] == 67, nc[:, None], value)
    value = tl.where(f[None, :] == 68, (nv - v)[:, None], value)
    value = tl.where(f[None, :] == 69, (nc - c)[:, None], value)
    value = tl.where(f[None, :] == 70, xx[:, None], value)
    value = tl.where(f[None, :] == 71, yy[:, None], value)
    w0 = tl.load(W0 + f[:, None] * 64 + k[None, :], f[:, None] < 72, 0)
    value = tl.dot(value, w0, input_precision=PREC) + tl.load(B0 + k)[None, :]
    value = value * tl.sigmoid(value)
    value = _linear64(value, W1, B1, PREC)
    normalized = _norm(value, NormW, NormB)
    tl.store(X + rows[:, None] * 64 + k[None, :], value, rows[:, None] < N)
    tl.store(XN + rows[:, None] * 64 + k[None, :], normalized, rows[:, None] < N)


@triton.jit
def _layer1(X, XN, Neighbors, EdgeWeights, WS, BS, WN, W0, B0, W1, B1,
            NormW, NormB, Y, YN, N: tl.constexpr, B: tl.constexpr, PREC: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, 64)
    value = _graph_value(X, XN, Neighbors, EdgeWeights, WS, BS, WN, W0, B0, W1, B1, N, B, PREC)
    normalized = _norm(value, NormW, NormB)
    tl.store(Y + rows[:, None] * 64 + k[None, :], value, rows[:, None] < N)
    tl.store(YN + rows[:, None] * 64 + k[None, :], normalized, rows[:, None] < N)


@triton.jit
def _layer2_heads(X, XN, Neighbors, EdgeWeights, WS, BS, WN, W0, B0, W1, B1,
                  FNormW, FNormB, FW0, FB0, FW1, FB1, HNormW, HNormB, HW0, HB0, HW1, HB1,
                  Rates, Output, N: tl.constexpr, B: tl.constexpr, PREC: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, 64)
    value = _graph_value(X, XN, Neighbors, EdgeWeights, WS, BS, WN, W0, B0, W1, B1, N, B, PREC)
    field = _linear64(_norm(value, FNormW, FNormB), FW0, FB0, PREC)
    field = field * tl.sigmoid(field)
    v = tl.sum(field * tl.load(FW1 + k * 2)[None, :], 1) + tl.load(FB1)
    c = tl.sum(field * tl.load(FW1 + k * 2 + 1)[None, :], 1) + tl.load(FB1 + 1)
    v = libdevice.tanh(v) * tl.load(Rates)
    c = libdevice.tanh(c) * tl.load(Rates + 1)
    hidden = _linear64(_norm(value, HNormW, HNormB), HW0, HB0, PREC)
    hidden = hidden * tl.sigmoid(hidden)
    hidden = libdevice.tanh(_linear64(hidden, HW1, HB1, PREC)) * .5
    tl.store(Output + rows * 66, v, rows < N)
    tl.store(Output + rows * 66 + 1, c, rows < N)
    tl.store(Output + rows[:, None] * 66 + 2 + k[None, :], hidden, rows[:, None] < N)


@triton.jit
def _region(State, Members, Counts, Centers, W0, B0, W1, B1, ContextW, Feedback,
             Gamma, Diffusion, Laplacian, Context, Output,
             N: tl.constexpr, R: tl.constexpr, MEMBERS: tl.constexpr, REGIONS: tl.constexpr):
    region = tl.program_id(0)
    members = tl.load(Members + region * MEMBERS + tl.arange(0, MEMBERS))
    k = tl.arange(0, 64)
    local = tl.load(State + members[:, None] * 66 + 2 + k[None, :], members[:, None] >= 0, 0)
    count = tl.load(Counts + region)
    hmean = tl.sum(local, 0) / count
    vmean = tl.sum(tl.load(State + members * 66, members >= 0, 0), 0) / count
    cmean = tl.sum(tl.load(State + members * 66 + 1, members >= 0, 0), 0) / count
    f = tl.arange(0, 128)
    source = tl.minimum(tl.maximum(f - 2, 0), 63)
    inputs = tl.gather(hmean, source, 0)
    inputs = tl.where(f == 0, vmean, inputs)
    inputs = tl.where(f == 1, cmean, inputs)
    inputs = tl.where(f == 66, tl.load(Centers + region * 2), inputs)
    inputs = tl.where(f == 67, tl.load(Centers + region * 2 + 1), inputs)
    o = tl.arange(0, 32)
    w0 = tl.load(W0 + f[:, None] * 32 + o[None, :], f[:, None] < 68, 0)
    drive = libdevice.tanh(tl.sum(inputs[:, None] * w0, 0) + tl.load(B0 + o))
    w1 = tl.load(W1 + o[:, None] * 24 + o[None, :], o[None, :] < 24, 0)
    drive = libdevice.tanh(tl.sum(drive[:, None] * w1, 0) + tl.load(B1 + o, o < 24, 0))
    memory = tl.load(State + (N + region) * 66 + o, o < 24, 0)
    wc = tl.load(ContextW + o[:, None] * 64 + k[None, :], o[:, None] < 24, 0)
    context = .25 * libdevice.tanh(tl.sum(memory[:, None] * wc, 0))
    tl.store(Context + region * 64 + k, context)
    j = tl.arange(0, 8)
    group = o // 8
    fb = tl.load(Feedback + group[:, None] * 64 + (o[:, None] % 8) * 8 + j[None, :], group[:, None] < 3, 0)
    hm = tl.load(State + (N + region) * 66 + group[:, None] * 8 + j[None, :], group[:, None] < 3, 0)
    feedback = libdevice.tanh(tl.sum(fb * hm, 1))
    gamma = tl.load(Gamma + group, o < 24, 0)
    diffusion = tl.load(Diffusion + group, o < 24, 0)
    rr = tl.arange(0, REGIONS)
    lap = tl.load(Laplacian + region * R + rr, rr < R, 0)
    all_memory = tl.load(State + (N + rr[:, None]) * 66 + o[None, :],
                         (rr[:, None] < R) & (o[None, :] < 24), 0)
    spatial = tl.sum(lap[:, None] * all_memory, 0)
    derivative = (drive - memory + .5 * feedback) * gamma - spatial * diffusion
    tl.store(Output + (N + region) * 66 + o, derivative, o < 24)
    padding = 24 + k
    tl.store(Output + (N + region) * 66 + padding, 0., padding < 66)


def transposed(module):
    return module.weight.detach().t().contiguous(), module.bias.detach().contiguous()


def graph_weights(layer):
    return (*transposed(layer.self_linear), layer.neighbor_linear.weight.detach().t().contiguous(),
            *transposed(layer.mlp[1]), *transposed(layer.mlp[3]))


class FusedRHS:
    def __init__(self, model, coords, graph, precision='tf32x3', block=32):
        self.model, self.coords, self.precision, self.block = model, coords, precision, block
        self.n, self.r = model.node_count, model.region_count
        self.indices = graph.coalesce().indices()[1].reshape(self.n, 7).contiguous()
        self.edge_weights = graph.coalesce().values().reshape(self.n, 7).contiguous()
        labels = model.region_index.cpu().numpy()
        self.member_count = triton.next_power_of_2(int(model.counts.max()))
        members = np.full((self.r, self.member_count), -1, dtype=np.int32)
        for region in range(self.r):
            row = np.flatnonzero(labels == region)
            members[region, :len(row)] = row
        self.members = torch.from_numpy(members).to(coords.device)
        self.context = coords.new_empty(self.r, 64)
        self.x, self.xn, self.y, self.yn = [coords.new_empty(self.n, 64) for _ in range(4)]
        self.encoder = (*transposed(model.state_encoder[0]), *transposed(model.state_encoder[2]))
        self.g1, self.g2 = [graph_weights(layer) for layer in model.graph_layers]
        self.field = (model.field_head[0].weight, model.field_head[0].bias,
                      *transposed(model.field_head[1]), *transposed(model.field_head[3]))
        self.hidden = (model.hidden_head[0].weight, model.hidden_head[0].bias,
                       *transposed(model.hidden_head[1]), *transposed(model.hidden_head[3]))
        self.drive = (*transposed(model.drive_net[0]), *transposed(model.drive_net[2]))
        self.context_weight = model.context_to_local.weight.detach().t().contiguous()
        self.feedback = model.feedback_matrix().detach().contiguous()
        self.gamma, self.diffusion = [value.detach().contiguous() for value in model.rates()]

    def __call__(self, state, coords, graph):
        state = state.reshape(self.n + self.r, 66)
        output = torch.empty_like(state)
        _region[(self.r,)](state, self.members, self.model.counts, self.model.region_coords,
                          *self.drive, self.context_weight, self.feedback, self.gamma, self.diffusion,
                          self.model.laplacian, self.context, output, self.n, self.r,
                          self.member_count, triton.next_power_of_2(self.r), num_warps=8)
        grid = (triton.cdiv(self.n, self.block),)
        _encode[grid](state, self.context, self.model.region_index, coords, self.indices, self.edge_weights,
                      *self.encoder, self.model.graph_layers[0].norm.weight, self.model.graph_layers[0].norm.bias,
                      self.x, self.xn, self.n, self.block, self.precision, num_warps=4)
        _layer1[grid](self.x, self.xn, self.indices, self.edge_weights, *self.g1,
                      self.model.graph_layers[1].norm.weight, self.model.graph_layers[1].norm.bias,
                      self.y, self.yn, self.n, self.block, self.precision, num_warps=4)
        _layer2_heads[grid](self.y, self.yn, self.indices, self.edge_weights, *self.g2,
                            *self.field, *self.hidden, self.model.field_rate_scale, output,
                            self.n, self.block, self.precision, num_warps=4)
        return output.unsqueeze(0)


class FastPureForecast:
    """Inference-only batch1 Pure H64/H24 backend, 0--500ms to saved2ms frames through2000ms."""

    def __init__(self, model, history, coords, adjacency):
        self.model = copy.deepcopy(model).eval()
        self.coords, self.adjacency = coords, adjacency
        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('highest')
        try:
            with torch.inference_mode():
                self.model._rhs = FusedRHS(self.model, coords, adjacency, precision='tf32x3', block=32)
                self.history = history.clone()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        warm = self._forecast(self.history)
                        del warm
                stream.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self._forecast(self.history)
                torch.cuda.synchronize()
        finally:
            torch.set_float32_matmul_precision(previous_precision)

    def _forecast(self, history):
        state = self.model.initial_state(history)
        output = history.new_empty(1, 750, self.model.node_count, 2)
        function = lambda value: self.model._rhs(value, self.coords, self.adjacency)
        for index in range(750):
            state = heun_step(function, state, 1.)
            state = heun_step(function, state, 1.)
            output[:, index].copy_(self.model.field(state))
        return output

    @torch.inference_mode()
    def __call__(self, history):
        self.history.copy_(history)
        self.graph.replay()
        return self.output.clone()
