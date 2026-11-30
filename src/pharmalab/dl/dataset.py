import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


class MolecularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, row_ids: np.ndarray):
        x, y, ids = map(np.asarray, (X, y, row_ids))
        if x.ndim != 2 or min(x.shape) == 0 or y.shape not in ((len(x),), (len(x), 1)):
            raise ValueError("Ожидаются непустая матрица X и одно значение LogS на строку")
        if ids.shape != (len(x),) or ids.dtype.kind not in "iu" or np.unique(ids).size != len(ids):
            raise ValueError("Каждой строке требуется уникальный целый row_id")
        if np.any(ids < 0) or int(ids.max()) > np.iinfo(np.int64).max:
            raise ValueError("row_id за пределами неотрицательного диапазона int64")
        if x.dtype.kind not in "iuf" or y.dtype.kind not in "iuf":
            raise ValueError("Признаки и LogS должны быть действительными числами")
        with np.errstate(over="ignore"):
            features = np.ascontiguousarray(x, dtype=np.float32)
            targets = np.ascontiguousarray(y.reshape(-1, 1), dtype=np.float32)
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError("Признаки и LogS должны быть конечными в float32")
        self.features = torch.from_numpy(features)
        self.targets = torch.from_numpy(targets)
        self.original_targets = np.ascontiguousarray(y.reshape(-1), dtype=np.float64)
        self.row_ids = torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int64))

    def __len__(self) -> int:
        return self.row_ids.numel()

    def __getitem__(self, index):
        if isinstance(index, list):
            indices = torch.tensor(index, dtype=torch.int64)
            return {"features": self.features.index_select(0, indices),
                    "target": self.targets.index_select(0, indices), "row_id": self.row_ids.index_select(0, indices)}
        return {"features": self.features[index], "target": self.targets[index], "row_id": self.row_ids[index]}


def create_dataloader(dataset: MolecularDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Размер батча должен быть положительным целым числом")
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    batches = BatchSampler(sampler, batch_size=batch_size, drop_last=False)
    return DataLoader(dataset, sampler=batches, batch_size=None, generator=generator, num_workers=0, pin_memory=False)
