# 快速推理用的历史编码器：用 Triton 融合核重写 GRU 编码和区域记忆更新（主线不调用）。
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice


@triton.jit
def _memory_rhs(hidden, drive, Feedback, Laplacian, Gamma, Diffusion,
                R: tl.constexpr, RPAD: tl.constexpr):
    rows, cols = tl.arange(0, RPAD), tl.arange(0, 32)
    feedback_weight = tl.load(Feedback + cols[:, None] * 32 + cols[None, :])
    feedback = libdevice.tanh(tl.dot(hidden, feedback_weight, input_precision='tf32x3'))
    spatial = tl.full((RPAD, 32), 0., tl.float32)
    inner = tl.arange(0, 32)
    for block in tl.range(triton.cdiv(R, 32), disable_licm=True):
        sources = block * 32 + inner
        weights = tl.load(Laplacian + rows[:, None] * R + sources[None, :],
                          (rows[:, None] < R) & (sources[None, :] < R), 0.)
        source_index = tl.broadcast_to(sources[:, None], (32, 32))
        selected = tl.gather(hidden, source_index, 0)
        spatial += tl.dot(weights, selected, input_precision='tf32x3')
    gamma = tl.load(Gamma + cols)
    diffusion = tl.load(Diffusion + cols)
    return (drive - hidden + .5 * feedback) * gamma[None, :] - spatial * diffusion[None, :]


@triton.jit
def _memory(Drives, Feedback, Laplacian, Gamma, Diffusion, Output,
            R: tl.constexpr, RPAD: tl.constexpr, T: tl.constexpr):
    rows, cols = tl.arange(0, RPAD), tl.arange(0, 32)
    hidden = tl.full((RPAD, 32), 0., tl.float32)
    for frame in tl.range(T, disable_licm=True):
        drive = tl.load(Drives + (frame * R + rows[:, None]) * 24 + cols[None, :],
                        (rows[:, None] < R) & (cols[None, :] < 24), 0.)
        k1 = _memory_rhs(hidden, drive, Feedback, Laplacian, Gamma, Diffusion, R, RPAD)
        total = hidden + k1 / 3.
        k2 = _memory_rhs(hidden + k1, drive, Feedback, Laplacian, Gamma, Diffusion, R, RPAD)
        total += (2. / 3.) * k2
        k3 = _memory_rhs(hidden + k2, drive, Feedback, Laplacian, Gamma, Diffusion, R, RPAD)
        total += (2. / 3.) * k3
        k4 = _memory_rhs(hidden + 2 * k3, drive, Feedback, Laplacian, Gamma, Diffusion, R, RPAD)
        hidden = total + k4 / 3.
    tl.store(Output + rows[:, None] * 24 + cols[None, :], hidden,
             (rows[:, None] < R) & (cols[None, :] < 24))


@triton.jit
def _history(Gates, Nodes, Starts, Counts, WH, BH, Local, Partial,
             N: tl.constexpr, R: tl.constexpr, T: tl.constexpr, BLOCKS: tl.constexpr,
             B: tl.constexpr):
    region, block = tl.program_id(0), tl.program_id(1)
    rows = block * B + tl.arange(0, B)
    indices = tl.load(Nodes + tl.load(Starts + region) + rows,
                      rows < tl.load(Counts + region), 0)
    valid = rows < tl.load(Counts + region)
    k = tl.arange(0, 64)
    hidden = tl.full((B, 64), 0, tl.float32)
    for frame in tl.range(T, disable_licm=True):
        base = (frame * N + indices[:, None]) * 192 + k[None, :]
        ir = tl.load(Gates + base, valid[:, None], 0.)
        hr = tl.dot(hidden, tl.load(WH + k[:, None] * 192 + k[None, :]), input_precision='tf32x3') + tl.load(BH + k)[None, :]
        reset = tl.sigmoid(ir + hr)
        iz = tl.load(Gates + base + 64, valid[:, None], 0.)
        hz = tl.dot(hidden, tl.load(WH + k[:, None] * 192 + k[None, :] + 64), input_precision='tf32x3') + tl.load(BH + k + 64)[None, :]
        update = tl.sigmoid(iz + hz)
        inn = tl.load(Gates + base + 128, valid[:, None], 0.)
        hn = tl.dot(hidden, tl.load(WH + k[:, None] * 192 + k[None, :] + 128), input_precision='tf32x3') + tl.load(BH + k + 128)[None, :]
        candidate = libdevice.tanh(inn + reset * hn)
        hidden = candidate + update * (hidden - candidate)
        hidden = tl.where(valid[:, None], hidden, 0.)
        pooled = tl.sum(hidden, 0)
        tl.store(Partial + ((frame * R + region) * BLOCKS + block) * 64 + k, pooled)
    tl.store(Local + indices[:, None] * 64 + k[None, :], hidden, valid[:, None])


class FastEncoder:
    def __init__(self, encoder, block=16):
        self.encoder, self.block = encoder, block
        labels = encoder.region_index
        self.nodes = labels.argsort().contiguous()
        self.counts = torch.bincount(labels, minlength=encoder.region_count)
        self.starts = self.counts.cumsum(0) - self.counts
        self.blocks = triton.cdiv(int(self.counts.max()), block)
        cell = encoder.history_cell
        self.wh, self.bh = cell.weight_hh.T.contiguous(), cell.bias_hh.contiguous()
        feedback = torch.block_diag(*encoder.feedback_matrix().unbind()).T
        self.feedback = torch.nn.functional.pad(feedback, (0, 8, 0, 8)).contiguous()
        gamma, diffusion = encoder.rates()
        self.gamma = torch.nn.functional.pad(gamma.repeat_interleave(8), (0, 8)).contiguous()
        self.diffusion = torch.nn.functional.pad(diffusion.repeat_interleave(8), (0, 8)).contiguous()

    def __call__(self, history):
        model = self.encoder
        frames, nodes = history.shape[1:3]
        local = history.new_empty(nodes, 64)
        partial = history.new_empty(frames, model.region_count, self.blocks, 64)
        fields = history[0]
        deltas = torch.cat((torch.zeros_like(fields[:1]), fields[1:] - fields[:-1]), 0)
        observed = model.observation_encoder(torch.cat((fields, deltas), -1))
        gates = torch.nn.functional.linear(observed, model.history_cell.weight_ih, model.history_cell.bias_ih)
        _history[(model.region_count, self.blocks)](
            gates, self.nodes, self.starts, self.counts, self.wh, self.bh, local, partial,
            nodes, model.region_count, frames, self.blocks, self.block,
            num_warps=4, num_stages=1)
        local_mean = partial.sum(2) / model.counts[None, :, None]
        field_mean = history.new_zeros(frames, model.region_count, 2)
        field_mean.index_add_(1, model.region_index, history[0])
        field_mean = field_mean / model.counts[None, :, None]
        centers = model.region_coords[None].expand(frames, -1, -1)
        drives = model.drive_net(torch.cat((field_mean, local_mean, centers), -1))
        memory = history.new_empty(1, model.region_count, model.memory_dim)
        _memory[(1,)](drives, self.feedback, model.laplacian, self.gamma, self.diffusion,
                       memory, model.region_count, triton.next_power_of_2(model.region_count),
                       frames, num_warps=16, num_stages=1)
        return model.pack(torch.cat((history[:, -1], local[None]), -1), memory)
