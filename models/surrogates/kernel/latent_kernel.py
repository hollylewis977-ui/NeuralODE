# 轨迹检索代理器的改进版 LatentKernelForecast：检索时再加上原 ODE 编码器算出的隐状态（主线不调用）。
from pathlib import Path

import torch
from torch import nn

from configs.data_loader import Scaler
from models.common.trainer import restore_model
from models.Pure_ODE.acceleration.fast_encoder import FastEncoder
from models.surrogates.kernel.kernel_model import load_kernel


class EncoderGraph:
    def __init__(self, encoder, history):
        self.history = history[:, :251].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                encoder(self.history)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.state = encoder(self.history)
        torch.cuda.synchronize()

    def __call__(self, history):
        self.history.copy_(history[:, :251])
        self.graph.replay()
        return self.state.clone()


class LatentKernelForecast(nn.Module):
    def __init__(self, base, encoder, metric, mix, neighbors):
        super().__init__()
        self.base, self.encoder = base, encoder
        self.mix, self.neighbors = mix, neighbors
        self.encoder_graph = None
        for key in ('encoded_features', 'encoded_scale'):
            self.register_buffer(key, metric[key].cuda())
        self.raw_pair_scale = metric['raw_pair_scale']
        self.encoded_pair_scale = metric['encoded_pair_scale']

    @torch.inference_mode()
    def prepare(self, history):
        self.fast_encoder = FastEncoder(self.encoder)
        self.encoder_graph = EncoderGraph(self.fast_encoder, history)

    @torch.inference_mode()
    def query_features(self, history):
        state = self.encoder_graph(history)
        local = state[0, :self.encoder.node_count, 2:].index_select(0, self.base.node_indices)
        memory = self.encoder.global_state(state)[0]
        latent = torch.cat((local.half().float().flatten(), memory.half().float().flatten())) / self.encoded_scale
        query = history[0].index_select(0, self.base.frame_indices).index_select(1, self.base.node_indices).flatten()
        return query, latent

    @torch.inference_mode()
    def select_from_features(self, query, latent, exclude_index=None):
        latent_distance = (self.encoded_features - latent[None]).double().square().mean(-1)
        distance = (self.base.reference_features - query[None]).double().square().mean(-1)
        mixed = (1 - self.mix) * distance / self.raw_pair_scale + self.mix * latent_distance / self.encoded_pair_scale
        if exclude_index is not None:
            mixed[exclude_index] = torch.inf
        indices = mixed.argsort(stable=True)[:self.neighbors]
        weights = (-mixed[indices] / (mixed[indices[-1]] + 1e-12)).exp()
        return indices, (weights / weights.sum()).float()

    @torch.inference_mode()
    def select_with_features(self, history, exclude_index=None):
        query, latent = LatentKernelForecast.query_features(self, history)
        indices, weights = LatentKernelForecast.select_from_features(self, query, latent, exclude_index)
        return indices, weights, query, latent

    @torch.inference_mode()
    def select(self, history):
        indices, weights, _, _ = LatentKernelForecast.select_with_features(self, history)
        return indices, weights

    @torch.inference_mode()
    def forward(self, history):
        indices, weights = self.select(history)
        selected = self.base.coefficients.index_select(0, indices).float()
        combined = (selected * weights[:, None, None, None]).sum(0)
        fields = self.base.reference_fields.index_select(0, indices).float()
        anchor = (fields * weights[:, None, None]).sum(0)
        future = (combined.flatten(0, 1) @ self.base.time_basis.T).reshape(self.base.node_count, 2, 750).permute(2, 0, 1)
        prediction = future + anchor + self.base.anchor_decay[:, None, None] * (history[0, 250] - anchor)
        return prediction[None].contiguous()


def load_latent_kernel(trajectory_path, encoder_path, device='cuda'):
    folder = Path(encoder_path)
    saved = torch.load(folder / 'encoder.pt', map_location='cpu', weights_only=False)
    encoder = restore_model(saved, device)[0].eval().requires_grad_(False)
    metric = torch.load(folder / 'metric.pt', map_location='cpu', weights_only=False)
    metadata = torch.load(folder / 'policy.pt', map_location='cpu', weights_only=False)
    base, scaler, base_metadata = load_kernel(trajectory_path, device)
    model = LatentKernelForecast(base, encoder, metric, metadata['mix'], metadata['neighbors']).eval()
    return model, scaler, {**base_metadata, **metadata}
