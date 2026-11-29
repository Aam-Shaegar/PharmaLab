import json
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import PROJECT_ROOT
from .split import METHODS, SPLIT_NAMES
from .split_files import read_feature_arrays, sha256_path, verified_file


def load_split(
    split_name: str, feature_set: str, method: str = "hybrid_scaffold", *,
    processed_dir: Path = PROJECT_ROOT / "data" / "processed",
    lock_path: Path = PROJECT_ROOT / "configs" / "hybrid_scaffold_ids.json",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if split_name not in SPLIT_NAMES or method not in METHODS:
        raise ValueError(f"Неизвестная выборка или протокол: {split_name!r}, {method!r}")
    if feature_set not in ("descriptors", "morgan", "combined"):
        raise ValueError(f"Неизвестный набор признаков: {feature_set!r}")

    directory = processed_dir / "splits" / method
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["method"] != method:
        raise ValueError("Протокол в манифесте отличается от запрошенного")
    if sha256_path(processed_dir / "clean_dataset.csv") != manifest["dataset_sha256"]:
        raise ValueError("SHA-256 очищенного датасета отличается от манифеста разбиения")
    filename = f"{split_name}_ids.npy"
    digest = manifest["output_sha256"][filename]
    if method == "hybrid_scaffold":
        frozen = json.loads(lock_path.read_text(encoding="utf-8"))
        if digest != frozen[filename]:
            raise ValueError(f"Состав {split_name} отличается от зафиксированного основного разбиения")
    with verified_file(directory / filename, digest) as stream:
        ids = np.load(stream, allow_pickle=False)
    if (ids.dtype != np.int64 or ids.ndim != 1 or not len(ids)
            or ids[0] < 0 or np.any(ids[1:] <= ids[:-1]) or len(ids) != manifest[f"{split_name}_rows"]):
        raise ValueError(f"Неверные идентификаторы выборки в {filename}")

    arrays = read_feature_arrays(processed_dir / "features.npz", manifest["features_sha256"])
    if len(arrays["row_ids"]) != manifest["total_rows"]:
        raise ValueError("Размер общей матрицы признаков отличается от манифеста разбиения")
    positions = pd.Index(arrays["row_ids"]).get_indexer(ids)
    if np.any(positions < 0):
        raise ValueError("В исходных признаках отсутствует row_id запрошенной выборки")
    if feature_set == "descriptors":
        features = arrays["X_descriptors"][positions]
    elif feature_set == "morgan":
        features = arrays["X_morgan"][positions]
    else:
        features = np.concatenate(
            (arrays["X_descriptors"][positions], arrays["X_morgan"][positions]), axis=1, dtype=np.float64
        )
    return features, arrays["y"][positions], ids
