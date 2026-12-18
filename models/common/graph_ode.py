# 各模型共用的图部件：邻居平均 graph_mean、图层 GraphLayer、区域划分 coarse_geometry、RK4 单步。
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch import nn

from configs.data_loader import _blocked_by_holes


def graph_mean(x, adjacency):
    """Neighbour average of node features x [batch, nodes, width] through a row-normalized sparse adjacency."""
    batch, nodes, width = x.shape
    flat = x.permute(1, 0, 2).reshape(nodes, batch * width)
    return torch.sparse.mm(adjacency, flat).reshape(nodes, batch, width).permute(1, 0, 2)


class GraphLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.self_linear = nn.Linear(width, width)
        self.neighbor_linear = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x, adjacency):
        x_norm = self.norm(x)
        return x + self.mlp(self.self_linear(x_norm) + self.neighbor_linear(graph_mean(x_norm, adjacency)))


def coarse_geometry(coords, adjacency, bins=12, holes=True):
    """Connected regions; coarse edges descend from unblocked fine edges."""
    coords = np.asarray(coords, dtype=np.float64)
    rows, cols = adjacency.coalesce().indices().cpu().numpy()
    if holes:
        centers = np.array(((40, 40), (80, 40), (40, 80), (80, 80)), dtype=np.float64)
        valid = ~_blocked_by_holes(coords[rows], coords[cols], centers, 7.0)
        rows, cols = rows[valid], cols[valid]
    low, span = coords.min(0), np.maximum(np.ptp(coords, axis=0), 1e-12)
    cell = np.minimum(((coords - low) / span * bins).astype(np.int64), bins - 1)
    cell_id = cell[:, 0] + bins * cell[:, 1]
    same_cell = cell_id[rows] == cell_id[cols]
    inside = coo_matrix((np.ones(same_cell.sum()), (rows[same_cell], cols[same_cell])),
                        shape=(len(coords), len(coords))).tocsr()
    count, labels = connected_components(inside, directed=False)
    sizes = np.bincount(labels, minlength=count).astype(np.float32)
    weights = np.zeros((count, count), dtype=np.float32)
    np.add.at(weights, (labels[rows], labels[cols]), 1.0)
    weights = (weights + weights.T) / 2
    np.fill_diagonal(weights, 0)
    degree = weights.sum(1)
    laplacian = (np.diag(degree) - weights) / max(float(degree.max()), 1.0)
    normalized = 2 * (coords - low) / span - 1
    centers = np.zeros((count, 2), dtype=np.float64)
    np.add.at(centers, labels, normalized)
    centers /= sizes[:, None]
    return {'region_index': torch.from_numpy(labels), 'counts': torch.from_numpy(sizes),
            'laplacian': torch.from_numpy(laplacian),
            'region_coords': torch.tensor(centers, dtype=torch.float32)}


def rk4_step(function, state, dt):
    k1 = function(state)
    k2 = function(state + 0.5 * dt * k1)
    k3 = function(state + 0.5 * dt * k2)
    k4 = function(state + dt * k3)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

