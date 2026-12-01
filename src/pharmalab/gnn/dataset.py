import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from ..features import FEATURE_NAMES
from .graph_store import GraphStore


def _matrix(values, shape):
    arr = np.asarray(values)
    if arr.shape != shape or arr.dtype.kind not in "iuf":
        raise ValueError(f"Ожидался числовой массив размерности {shape}")
    with np.errstate(over="ignore"):
        matrix = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("При преобразовании в float32 обнаружены NaN или Inf")
    return torch.from_numpy(matrix)


class MolecularGraphDataset(Dataset):
    def __init__(self, graph_store: GraphStore, row_ids: np.ndarray, targets: np.ndarray,
                 descriptors: np.ndarray | None = None):
        ids = np.asarray(row_ids)
        if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
                or any(row_id not in graph_store.positions for row_id in ids)):
            raise ValueError("Каждой записи требуется уникальный row_id из GraphStore")
        self.store = graph_store
        self.row_ids = torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int64))
        targets = np.asarray(targets)
        if targets.shape not in ((len(ids),), (len(ids), 1)):
            raise ValueError("Каждому row_id требуется одно значение LogS")
        self.targets = _matrix(targets.reshape(-1, 1), (len(ids), 1))
        self.original_targets = np.ascontiguousarray(targets.reshape(-1), dtype=np.float64)
        self.descriptors = None if descriptors is None else _matrix(descriptors, (len(ids), len(FEATURE_NAMES)))

    def __len__(self) -> int:
        return len(self.row_ids)

    def __getitem__(self, index: int) -> Data:
        row_id = self.row_ids[index].reshape(1)
        graph = self.store.graph(row_id.item())
        graph.row_id = row_id
        graph.y = self.targets[index].reshape(1, 1)
        if self.descriptors is not None:
            graph.descriptors = self.descriptors[index].reshape(1, -1)
        return graph


def create_dataloader(dataset: MolecularGraphDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Размер батча должен быть положительным целым числом")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=False,
                      generator=torch.Generator().manual_seed(seed))
