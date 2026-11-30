import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from ..dataset import load_split
from ..features import calculate_descriptors
from ..fingerprints import calculate_fingerprint, combine_features
from ..molecules import parse_smiles
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path, verified_file
from .cross_validation import build_cv_folds
from .models.esol import build_esol_archive, extract_esol_features


@dataclass
class DevelopmentData:
    feature_set: str
    X_train: np.ndarray
    y_train: np.ndarray
    train_ids: np.ndarray
    train_smiles: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    validation_ids: np.ndarray
    validation_smiles: np.ndarray
    groups: np.ndarray
    folds: list


def features_from_smiles(smiles, feature_set: str) -> np.ndarray:
    if isinstance(smiles, str):
        smiles = [smiles]
    if feature_set not in ("descriptors", "morgan", "combined", "esol", "dummy"):
        raise ValueError(f"Неизвестный набор признаков: {feature_set}")
    rows = []
    for value in smiles:
        if feature_set == "esol":
            rows.append(extract_esol_features(value))
            continue
        mol = parse_smiles(value)
        if feature_set == "dummy":
            rows.append([0.0])
        elif feature_set == "morgan":
            rows.append(calculate_fingerprint(mol))
        else:
            vector = np.fromiter(calculate_descriptors(mol).values(), dtype=np.float64)
            rows.append(vector if feature_set == "descriptors" else combine_features(vector, calculate_fingerprint(mol)))
    if not rows:
        raise ValueError("Для прогноза нужна хотя бы одна структура")
    return np.stack(rows)


class DevelopmentDataset:
    def __init__(self, root: Path = PROJECT_ROOT, *, n_splits: int = 3):
        self.root = root
        self.processed = root / "data" / "processed"
        directory = self.processed / "splits" / "hybrid_scaffold"
        self.manifest_path = directory / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_bytes())
        if self.manifest["method"] != "hybrid_scaffold":
            raise ValueError("Этап 10 использует основное разбиение hybrid_scaffold")
        with verified_file(directory / "assignments.csv", self.manifest["output_sha256"]["assignments.csv"]) as stream:
            assignments = pd.read_csv(stream, usecols=["row_id", "canonical_smiles", "structural_group_id", "split"])
        clean = assignments[["row_id", "canonical_smiles"]]
        self._structures = clean.sort_values("row_id")
        if not assignments.row_id.is_unique:
            raise ValueError("Повторяющийся row_id в назначениях основного разбиения")
        self.partitions = {}
        self.lock_path = root / "configs/hybrid_scaffold_ids.json"
        for name in ("train", "validation"):
            x, y, ids = load_split(name, "descriptors", processed_dir=self.processed, lock_path=self.lock_path)
            part = assignments.loc[assignments.split.eq(name)].set_index("row_id").sort_index()
            if not np.array_equal(part.index, ids):
                raise ValueError(f"Назначения {name} расходятся с зафиксированными индексами")
            self.partitions[name] = (x, y, ids, part)
        train = self.partitions["train"][3]
        val = self.partitions["validation"][3]
        if len(train.index.intersection(val.index)) or np.intersect1d(train.structural_group_id, val.structural_group_id).size:
            raise ValueError("Структурное пересечение Train и Validation")
        self.groups = train.structural_group_id.to_numpy()
        self.folds = build_cv_folds(train.index.to_numpy(), self.groups, n_splits)
        self.fold_numbers = np.empty(len(train), dtype=np.int64)
        for i, (_, held_out) in enumerate(self.folds):
            self.fold_numbers[held_out] = i
        self.cv_path = directory / "cv_folds.csv"
        frame = pd.DataFrame({"row_id": train.index, "structural_group_id": self.groups, "cv_fold": self.fold_numbers})
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            frame.to_csv(tmp, index=False)
            tmp.replace(self.cv_path)
        finally:
            tmp.unlink(missing_ok=True)
        self._esol = None

    def _values(self, part_name, feature_set):
        x, y, ids, part = self.partitions[part_name]
        if feature_set == "dummy":
            x = np.zeros((len(ids), 1))
        elif feature_set == "esol":
            if self._esol is None:
                path = self.root / "data/interim/esol_features.npz"
                path.parent.mkdir(exist_ok=True, parents=True)
                build_esol_archive(self._structures, path)
                with np.load(path, allow_pickle=False) as archive:
                    self._esol = pd.DataFrame(archive["X_esol"], index=archive["row_ids"])
            x = self._esol.loc[ids].to_numpy()
        elif feature_set != "descriptors":
            x, aligned_y, aligned_ids = load_split(part_name, feature_set, processed_dir=self.processed, lock_path=self.lock_path)
            if not np.array_equal(ids, aligned_ids) or not np.array_equal(y, aligned_y):
                raise ValueError("Признаки и метки разошлись по row_id")
        return x, y, ids, part.canonical_smiles.to_numpy()

    def get(self, feature_set) -> DevelopmentData:
        return DevelopmentData(feature_set, *self._values("train", feature_set),
                               *self._values("validation", feature_set), self.groups, self.folds)

    def provenance(self) -> dict:
        return {"dataset_sha256": self.manifest["dataset_sha256"], "features_sha256": self.manifest["features_sha256"],
                "split_manifest_sha256": sha256_path(self.manifest_path), "cv_folds_sha256": sha256_path(self.cv_path)}
