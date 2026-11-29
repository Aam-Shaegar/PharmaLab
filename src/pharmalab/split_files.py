import hashlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES
from .fingerprints import MORGAN_CONFIG


def sha256_path(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def verified_file(path: Path, expected_sha256: str):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError(f"Контрольная сумма {path.name} расходится с манифестом")
        stream.seek(0)
        yield stream


def read_feature_arrays(path: Path, expected_sha256: str) -> dict[str, np.ndarray]:
    with verified_file(path, expected_sha256) as stream, np.load(stream, allow_pickle=False) as archive:
        if set(archive.files) != {"row_ids", "X_descriptors", "X_morgan", "y"}:
            raise ValueError("Нарушена схема архива признаков")
        arrays = dict(archive)
    ids = arrays["row_ids"]
    if ids.ndim != 1 or ids.dtype != np.int64 or np.any(ids < 0) or np.unique(ids).size != ids.size:
        raise ValueError("row_ids должны содержать уникальные неотрицательные int64")
    descriptors, morgan, targets = (arrays[k] for k in ("X_descriptors", "X_morgan", "y"))
    if descriptors.shape != (ids.size, len(FEATURE_NAMES)) or descriptors.dtype != np.float64:
        raise ValueError("Неверная размерность или тип дескрипторов")
    if morgan.shape != (ids.size, MORGAN_CONFIG["fingerprint_size"]) or morgan.dtype != np.uint8 or np.any(morgan > 1):
        raise ValueError("Неверная матрица Morgan")
    if targets.shape != ids.shape or targets.dtype != np.float64:
        raise ValueError("Неверный размер или тип вектора LogS")
    if not np.isfinite(descriptors).all() or not np.isfinite(targets).all():
        raise ValueError("В признаках или LogS присутствуют NaN или Inf")
    return arrays
