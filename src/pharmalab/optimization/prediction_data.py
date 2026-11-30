import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..dataset import load_split
from ..dl.source import ExperimentSource
from ..ml.report import _predictions
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path
from .candidates import FAMILY_BY_MODEL


@contextmanager
def publish_directory(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as stage, TemporaryDirectory(dir=destination.parent) as backup:
        draft = Path(stage)
        previous = Path(backup) / destination.name
        yield draft
        if destination.exists():
            destination.rename(previous)
        try:
            draft.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise


def read_json(path):
    return json.loads(Path(path).read_bytes())


@dataclass(frozen=True)
class Candidate:
    model_name: str
    feature_set: str
    family: str
    origin: str
    directory: Path
    model_dir: Path
    cv_mae: float

    @property
    def model_id(self):
        return f"{self.origin}:{self.model_name}:{self.feature_set}"


def previous_candidates(root=PROJECT_ROOT):
    models = []
    for origin, folder in (("stage10", "classical"), ("stage11", "mlp")):
        table = pd.read_csv(root / "reports" / folder / "leaderboard.csv")
        for row in table.loc[table.status.eq("success")].itertuples():
            directory = (root / row.artifact_path).parent
            family = FAMILY_BY_MODEL.get(row.model_name, "baseline")
            models.append(Candidate(row.model_name, row.feature_set, family, origin, directory, directory, row.cv_mae_mean))
    return models


def optimized_candidates(artifacts, reports):
    models = []
    selected = pd.read_csv(reports / "selected_candidates.csv")
    if not len(selected) or selected.model_family.duplicated().any() or selected.model_name.duplicated().any():
        raise ValueError("Для оптимизации требуется один кандидат от каждого семейства")
    for row in selected.itertuples():
        directory = artifacts / row.model_name
        metadata = read_json(directory / "metadata.json")
        if any(metadata[k] != getattr(row, k) for k in ("dataset_sha256", "cv_folds_sha256")) or metadata["test_evaluated"]:
            raise ValueError("Источник обученной модели расходится с зафиксированным экспериментом")
        file = directory / "cv_metrics.json"
        if sha256_path(file) != metadata["output_sha256"][file.name]:
            raise ValueError("Изменились оценки модели на фолдах")
        metrics = read_json(file)
        models.append(Candidate(row.model_name, row.feature_set, row.model_family, "stage12", directory,
                                directory / "model", float(metrics["cv_mae_mean"])))
    return models


def ensemble_candidates(artifacts):
    models = []
    for strategy in ("uniform", "weighted"):
        directory = artifacts / "ensemble" / strategy
        metrics = read_json(directory / "metrics.json")
        models.append(Candidate(f"ensemble_{strategy}", "mixed", "ensemble", "stage12", directory,
                                directory, float(metrics["cv_mae_mean"])))
    return models


def reference_targets(source, partition):
    if partition not in ("train", "validation"):
        raise ValueError("Нужен Train или Validation")
    _, y, ids = load_split(partition, "descriptors", processed_dir=source.processed, lock_path=source.lock_path)
    if not np.array_equal(ids, source.rows[partition].index):
        raise ValueError("Порядок эталонных меток расходится с назначениями выборок")
    return pd.Series(y, index=pd.Index(ids, name="row_id"))


def fold_series(source: ExperimentSource):
    ids = source.rows["train"].index
    folds = np.full(len(ids), -1, dtype=np.int32)
    for number, (_, held_out) in enumerate(source.folds):
        folds[held_out] = number
    return pd.Series(folds, index=ids, name="cv_fold")


def aligned_predictions(directory, file, actual, folds=None):
    path = directory / file
    meta_path = directory / "metadata.json"
    if meta_path.is_file():
        info = read_json(meta_path)
        digest = info.get("output_sha256", {}).get(file)
        if digest is not None and sha256_path(path) != digest:
            raise ValueError(f"Изменился файл прогнозов {path}")
    frame = _predictions(path, actual)
    if folds is not None:
        mapping = pd.read_csv(path, usecols=["row_id", "cv_fold"]).set_index("row_id")
        if not np.array_equal(mapping.loc[actual.index, "cv_fold"], folds.loc[actual.index]):
            raise ValueError(f"Неверные номера CV-фолдов в {path}")
    return frame.predicted_logs
