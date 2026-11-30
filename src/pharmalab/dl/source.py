import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset import load_split
from ..ml.cross_validation import validate_cv_folds
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path, verified_file


class ExperimentSource:
    def __init__(self, root: Path = PROJECT_ROOT):
        self.processed = root / "data/processed"
        self.lock_path = root / "configs/hybrid_scaffold_ids.json"
        directory = self.processed / "splits/hybrid_scaffold"
        path = directory / "manifest.json"
        manifest = json.loads(path.read_bytes())
        if manifest["method"] != "hybrid_scaffold":
            raise ValueError("Для MLP требуется основной протокол hybrid_scaffold")
        with verified_file(directory / "assignments.csv", manifest["output_sha256"]["assignments.csv"]) as stream:
            assignments = pd.read_csv(stream, usecols=["row_id", "structural_group_id", "canonical_smiles", "split"])
        if assignments.row_id.duplicated().any():
            raise ValueError("В назначениях основной выборки повторяется row_id")
        self.rows = {part: assignments.loc[assignments.split.eq(part)].set_index("row_id").sort_index()
                     for part in ("train", "validation")}
        lock = json.loads((root / "configs/hybrid_scaffold_cv.json").read_bytes())
        if lock["n_splits"] != 3:
            raise ValueError("Для этапа 11 требуются три фолда этапа 10")
        with verified_file(directory / "cv_folds.csv", lock["sha256"]) as stream:
            table = pd.read_csv(stream)
        train = self.rows["train"]
        if (list(table.columns) != ["row_id", "structural_group_id", "cv_fold"] or
                not np.array_equal(table.row_id, train.index) or
                not np.array_equal(table.structural_group_id, train.structural_group_id) or
                set(table.cv_fold) != set(range(lock["n_splits"]))):
            raise ValueError("Строки или структурные группы CV расходятся с зафиксированным Train")
        numbers = table.cv_fold.to_numpy()
        self.folds = [(np.flatnonzero(numbers != k), np.flatnonzero(numbers == k)) for k in range(lock["n_splits"])]
        validate_cv_folds(self.folds, train.index.to_numpy(), train.structural_group_id.to_numpy())
        if np.intersect1d(train.structural_group_id, self.rows["validation"].structural_group_id).size:
            raise ValueError("В Train и Validation есть общие структурные группы")
        self.provenance = {"dataset_sha256": manifest["dataset_sha256"], "features_sha256": manifest["features_sha256"],
                           "split_manifest_sha256": sha256_path(path), "cv_folds_sha256": lock["sha256"]}

    def _load(self, partition, feature_set):
        if partition not in self.rows:
            raise ValueError("Доступны только Train и Validation")
        x, y, ids = load_split(partition, feature_set, processed_dir=self.processed, lock_path=self.lock_path)
        if not np.array_equal(self.rows[partition].index, ids):
            raise ValueError(f"Индексы {partition} не совпадают с назначениями разбиения")
        return x, y, ids

    def training_arrays(self, feature_set):
        return self._load("train", feature_set)

    def train(self, feature_set):
        from .experiment import TrainData
        return TrainData(*self.training_arrays(feature_set), self.folds, self.rows["train"].structural_group_id.to_numpy())

    def validation(self, feature_set):
        from .experiment import ValidationData
        return ValidationData(*self._load("validation", feature_set), self.rows["validation"].canonical_smiles.to_numpy())
