# 数据读取：打开 batch_*.npz，把 V/Ca 归一化到 [0,1]，建 7 邻居参考图，按文件划分 train/val/test。
import hashlib
import json
import random
import struct
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree


class NpzBatch:
    """Memory-map the uncompressed NPY members inside one batch NPZ."""

    def __init__(self, path):
        self.path = Path(path)
        self.arrays = {}

    def array(self, name):
        if name in self.arrays:
            return self.arrays[name]
        with zipfile.ZipFile(self.path) as archive:
            info = archive.getinfo(f"{name}.npy")
        with self.path.open("rb") as stream:
            stream.seek(info.header_offset)
            filename_length, extra_length = struct.unpack_from("<HH", stream.read(30), 26)
            stream.seek(info.header_offset + 30 + filename_length + extra_length)
            version = np.lib.format.read_magic(stream)
            shape, fortran_order, dtype = getattr(np.lib.format, f"read_array_header_{version[0]}_{version[1]}")(stream)
            offset = stream.tell()
        value = np.memmap(self.path, mode="r", dtype=dtype, shape=shape, offset=offset,
                          order="F" if fortran_order else "C")
        self.arrays[name] = value
        return value

    @property
    def shape(self):
        return self.array("u").shape

    def fields(self, sample, start, stop):
        """[frames, nodes, 2] with V in mV and Ca in mM."""
        voltage = np.asarray(self.array("u")[sample, start:stop], dtype=np.float32)
        calcium = np.asarray(self.array("ca")[sample, start:stop], dtype=np.float32)
        return np.stack((voltage, calcium), axis=-1)

    def close(self):
        for value in self.arrays.values():
            mmap = getattr(value, "_mmap", None)
            if mmap is not None:
                mmap.close()
        self.arrays.clear()


class BatchCache:
    def __init__(self, max_open=3):
        self.max_open = max_open
        self.cache = OrderedDict()

    def get(self, path):
        key = str(Path(path).resolve())
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        batch = NpzBatch(key)
        self.cache[key] = batch
        if len(self.cache) > self.max_open:
            self.cache.popitem(last=False)[1].close()
        return batch

    def close(self):
        for batch in self.cache.values():
            batch.close()
        self.cache.clear()


class Scaler:
    """Linear map of V (mV) and Ca (mM) onto [0, 1]."""

    def __init__(self, v_min=-100.0, v_max=50.0, ca_min=0.0, ca_max=0.0012):
        self.minimum = np.array([v_min, ca_min], dtype=np.float32)
        self.scale = np.array([v_max - v_min, ca_max - ca_min], dtype=np.float32)

    def encode(self, value):
        return (value - self.minimum) / self.scale

    def decode(self, value):
        return value * self.scale + self.minimum

    def state_dict(self):
        return {"v_min": float(self.minimum[0]), "v_max": float(self.minimum[0] + self.scale[0]),
                "ca_min": float(self.minimum[1]), "ca_max": float(self.minimum[1] + self.scale[1])}

    @classmethod
    def from_state_dict(cls, values):
        return cls(**values)


def _blocked_by_holes(origins, targets, centers, radius):
    direction = targets - origins
    length_squared = np.sum(direction * direction, axis=1)
    center_vectors = centers[None] - origins[:, None]
    projection = np.sum(center_vectors * direction[:, None], axis=2)
    projection /= np.maximum(length_squared[:, None], 1e-12)
    projection = np.clip(projection, 0.0, 1.0)
    closest = origins[:, None] + projection[..., None] * direction[:, None]
    return np.any(np.sum((closest - centers[None]) ** 2, axis=2) < radius**2, axis=1)


def reference_graph(coords, k=7, device="cpu"):
    """Row-normalized sparse adjacency of the hole-aware 7-neighbour graph used by the v10 generator."""
    coords = np.asarray(coords, dtype=np.float64)
    centers = np.array(((40, 40), (80, 40), (40, 80), (80, 80)), dtype=np.float64)
    candidate_count = min(coords.shape[0] - 1, max(k, 24))
    candidates = cKDTree(coords).query(coords, k=candidate_count + 1)[1][:, 1:]
    neighbors = np.empty((coords.shape[0], k), dtype=np.int64)
    accepted = np.zeros(coords.shape[0], dtype=np.int64)
    for rank in range(candidate_count):
        candidate = candidates[:, rank]
        blocked = _blocked_by_holes(coords, coords[candidate], centers, 7.5)
        rows = np.flatnonzero((accepted < k) & ~blocked)
        neighbors[rows, accepted[rows]] = candidate[rows]
        accepted[rows] += 1
        if np.all(accepted == k):
            break
    for row in np.flatnonzero(accepted < k):
        used = set(neighbors[row, : accepted[row]].tolist())
        for candidate in candidates[row]:
            if int(candidate) not in used:
                neighbors[row, accepted[row]] = candidate
                accepted[row] += 1
                used.add(int(candidate))
            if accepted[row] == k:
                break
    rows = np.repeat(np.arange(coords.shape[0], dtype=np.int64), k)
    indices = torch.from_numpy(np.stack((rows, neighbors.reshape(-1)))).to(device)
    values = torch.full((rows.size,), 1.0 / k, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, (coords.shape[0], coords.shape[0]), device=device).coalesce()


def normalize_coords(coords):
    coords = np.asarray(coords, dtype=np.float32)
    low, high = coords.min(0), coords.max(0)
    return (2.0 * (coords - low) / (high - low + 1e-8) - 1.0).astype(np.float32)


def load_data(data_dir, device, train_batches=20, val_batches=2, k=7, cache_size=3):
    files = sorted(Path(data_dir).glob("batch_*.npz"))
    cache = BatchCache(cache_size)
    first = cache.get(files[0])
    coords = np.array(first.array("x_uni")[0], dtype=np.float32, copy=True)
    return {
        "files": files,
        "train": files[:train_batches],
        "val": files[train_batches : train_batches + val_batches],
        "test": files[train_batches + val_batches :],
        "cache": cache,
        "shape": first.shape,
        "nodes": first.shape[2],
        "coords_physical": coords,
        "coords": torch.from_numpy(normalize_coords(coords)).to(device),
        "adjacency": reference_graph(coords, k, device),
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
