import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from ..split_files import verified_file
from .atom_features import NODE_FEATURE_DIM
from .bond_features import EDGE_FEATURE_DIM


class GraphStore:
    def __init__(self, *, row_ids, node_ptr, edge_ptr, node_features, edge_index, edge_features):
        if (row_ids.dtype != np.int64 or row_ids.ndim != 1 or len(row_ids) == 0
                or np.any(row_ids < 0) or np.unique(row_ids).size != len(row_ids)):
            raise ValueError("Графам требуются уникальные неотрицательные row_id типа int64")
        for ptr, minimum in ((node_ptr, 1), (edge_ptr, 0)):
            if (ptr.dtype != np.int64 or ptr.shape != (len(row_ids) + 1,) or ptr[0] != 0
                    or np.any(np.diff(ptr) < minimum)):
                raise ValueError("Нарушены границы графов в NPZ")
        if (node_features.shape != (node_ptr[-1], NODE_FEATURE_DIM) or node_features.dtype != np.float32
                or edge_features.shape != (edge_ptr[-1], EDGE_FEATURE_DIM) or edge_features.dtype != np.float32
                or edge_index.shape != (2, edge_ptr[-1]) or edge_index.dtype != np.int64):
            raise ValueError("Размерности или типы плоских массивов расходятся со схемой графов")
        if not np.isfinite(node_features).all() or not np.isfinite(edge_features).all():
            raise ValueError("В графовых признаках есть NaN или Inf")
        node_counts = np.diff(node_ptr)
        owners = np.repeat(np.arange(len(row_ids)), np.diff(edge_ptr))
        source, target = edge_index
        if np.any(edge_index < 0) or np.any(edge_index >= node_counts[owners]) or np.any(source == target):
            raise ValueError("Архив содержит петлю или неверный локальный индекс атома")
        width = node_counts.max()
        forward = (owners * width + source) * width + target
        reverse = (owners * width + target) * width + source
        ordering, backward = np.argsort(forward), np.argsort(reverse)
        keys = forward[ordering]
        if (np.any(keys[1:] == keys[:-1]) or not np.array_equal(keys, reverse[backward])
                or not np.array_equal(edge_features[ordering], edge_features[backward])):
            raise ValueError("В архиве отсутствуют согласованные пары направленных рёбер")
        self.row_ids = row_ids
        self.positions = {int(row_id): i for i, row_id in enumerate(row_ids)}
        self.node_ptr = node_ptr
        self.edge_ptr = edge_ptr
        self.node_features = torch.from_numpy(node_features)
        self.edge_index = torch.from_numpy(edge_index)
        self.edge_features = torch.from_numpy(edge_features)

    @classmethod
    def load(cls, path: Path, expected_sha256: str | None = None):
        path = Path(path)
        if expected_sha256 is None:
            manifest = path.with_name("graph_manifest.json")
            if manifest.exists():
                expected_sha256 = json.loads(manifest.read_bytes())["graphs_sha256"]
        source = verified_file(path, expected_sha256) if expected_sha256 is not None else path.open("rb")
        with source as stream, np.load(stream, allow_pickle=False) as archive:
            if set(archive.files) != {"row_ids", "node_features", "edge_index", "edge_features", "node_ptr", "edge_ptr"}:
                raise ValueError("Неверные поля архива графов")
            return cls(**dict(archive))

    @classmethod
    def from_graphs(cls, row_ids: np.ndarray, graphs: Sequence[Data]):
        if not graphs or len(row_ids) != len(graphs):
            raise ValueError("Каждому row_id требуется один граф")
        return cls(row_ids=np.asarray(row_ids),
                   node_ptr=np.cumsum([0, *(g.num_nodes for g in graphs)], dtype=np.int64),
                   edge_ptr=np.cumsum([0, *(g.num_edges for g in graphs)], dtype=np.int64),
                   node_features=np.concatenate([g.x.numpy() for g in graphs]),
                   edge_features=np.concatenate([g.edge_attr.numpy() for g in graphs]),
                   edge_index=np.concatenate([g.edge_index.numpy() for g in graphs], axis=1))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, row_ids=self.row_ids, node_ptr=self.node_ptr, edge_ptr=self.edge_ptr,
                            node_features=self.node_features.numpy(), edge_index=self.edge_index.numpy(),
                            edge_features=self.edge_features.numpy())

    def graph(self, row_id: int) -> Data:
        i = self.positions[row_id]
        start, stop = self.node_ptr[i:i + 2]
        first, last = self.edge_ptr[i:i + 2]
        return Data(x=self.node_features[start:stop], edge_index=self.edge_index[:, first:last],
                    edge_attr=self.edge_features[first:last], num_nodes=int(stop - start))
