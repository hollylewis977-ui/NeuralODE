# 轨迹检索代理器 KernelForecast：在训练病例里找最相近的几条轨迹，加权合成 502–2000 ms 的预测（主线不调用）。
import torch
from torch import nn


class KernelForecast(nn.Module):
    def __init__(self, state, neighbors):
        super().__init__()
        self.neighbors = neighbors
        for name, value in state.items():
            self.register_buffer(name, value)
        self.node_count = self.reference_fields.shape[1]
        self.rank = self.time_basis.shape[1]

    def select(self, history):
        query = history[0].index_select(0, self.frame_indices).index_select(1, self.node_indices).flatten()
        distance = (self.reference_features - query[None]).double().square().mean(-1)
        indices = distance.argsort(stable=True)[:self.neighbors]
        weights = (-distance[indices] / (distance[indices[-1]] + 1e-12)).exp()
        return indices, (weights / weights.sum()).float()

    @torch.inference_mode()
    def forward(self, history):
        indices, weights = self.select(history)
        selected = self.coefficients.index_select(0, indices).float()
        combined = (selected * weights[:, None, None, None]).sum(0)
        fields = self.reference_fields.index_select(0, indices).float()
        anchor = (fields * weights[:, None, None]).sum(0)
        future = (combined.flatten(0, 1) @ self.time_basis.T).reshape(self.node_count, 2, 750).permute(2, 0, 1)
        prediction = future + anchor + self.anchor_decay[:, None, None] * (history[0, 250] - anchor)
        return prediction[None].contiguous()


def load_kernel(path, device='cuda'):
    from pathlib import Path
    from configs.data_loader import Scaler

    folder = Path(path)
    saved = torch.load(folder / 'metadata.pt', map_location='cpu', weights_only=False, mmap=True)
    state = saved['state_dict']
    state['coefficients'] = torch.empty(saved['coefficient_shape'], dtype=torch.float16, device=device)
    for shard in saved['shards']:
        chunk = torch.load(folder / shard['file'], map_location='cpu', weights_only=False, mmap=True)
        state['coefficients'][shard['start']:shard['stop']].copy_(chunk['coefficients'])
    model = KernelForecast(state, saved['neighbors']).to(device).eval()
    metadata = {key: value for key, value in saved.items() if key != 'state_dict'}
    return model, Scaler.from_state_dict(saved['normalization']), metadata
