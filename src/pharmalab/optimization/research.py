import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..dataset import load_split
from ..features import FEATURE_NAMES
from ..ml.artifacts import load_model
from ..ml.metrics import calculate_metrics
from ..ml.runtime import call_with_model_runtime
from ..split_files import verified_file
from .candidates import FAMILY_BY_MODEL


def finalists(artifacts, reports, families=None):
    selected = pd.read_csv(Path(reports) / "selected_candidates.csv")
    if selected.model_name.duplicated().any() or selected.model_family.duplicated().any():
        raise ValueError("Кандидаты в семействах повторяются")
    result = []
    for row in selected.itertuples():
        folder = Path(artifacts) / row.model_name
        if FAMILY_BY_MODEL.get(row.model_name) != row.model_family:
            raise ValueError(f"Неизвестное семейство модели {row.model_name}")
        if families and row.model_family not in {"tree", "mlp"}:
            continue
        metadata = json.loads((folder / "metadata.json").read_bytes())
        if (metadata["test_evaluated"] or metadata["dataset_sha256"] != row.dataset_sha256
                or metadata["cv_folds_sha256"] != row.cv_folds_sha256):
            raise ValueError("Манифест эксперимента расходится с данными или фолдами кандидата")
        with verified_file(folder / "best_params.json", metadata["output_sha256"]["best_params.json"]) as stream:
            config = json.load(stream)
        if config["model_name"] != row.model_name or config["feature_set"] != row.feature_set:
            raise ValueError(f"Гиперпараметры не соответствуют выбранному кандидату {row.model_name}")
        result.append({**config, "folder": folder})
    expected = 2 if families else 4
    if len(result) != expected:
        raise ValueError(f"Для исследования требуется моделей: {expected}")
    return result


def validation_arrays(source, feature_set):
    x, y, ids = load_split("validation", feature_set, processed_dir=source.processed, lock_path=source.lock_path)
    if not np.array_equal(ids, source.rows["validation"].index):
        raise ValueError("Состав Validation изменился")
    return x, y, ids


def with_runtime(candidate, function, *args):
    backend = "torch" if candidate["model_name"].startswith("mlp_") else candidate["model_name"]
    return call_with_model_runtime(backend, function, candidate, *args)


def load_predictor(candidate):
    folder = candidate["folder"] / "model"
    if candidate["model_name"].startswith("mlp_"):
        from ..dl.experiment import load_predictor as load_network
        return load_network(folder)
    return load_model(folder)


def scale_selected(X, hold, names):
    indices = np.flatnonzero(np.isin(names, FEATURE_NAMES))
    x = np.array(X, dtype=np.float32, order="C", copy=True)
    v = np.array(hold, dtype=np.float32, order="C", copy=True)
    if len(indices):
        scaler = StandardScaler().fit(X[:, indices])
        x[:, indices] = scaler.transform(X[:, indices])
        v[:, indices] = scaler.transform(hold[:, indices])
    return x, v


def evaluate_fit(candidate, feature_set, names, train, validation, seed, early_stopping=False):
    x, y, ids = train
    v, target, valid_ids = validation
    model_name = candidate["model_name"]
    started = perf_counter()
    best_epoch = None
    if model_name.startswith("mlp_"):
        import torch
        from .objectives import fit_mlp

        x, v = scale_selected(x, v, names)
        network, history = fit_mlp(model_name.removeprefix("mlp_"), candidate["params"], x, y, ids,
                                   validation=(v, target, valid_ids) if early_stopping else None,
                                   seed=seed, epochs=None if early_stopping else candidate["refit_epochs"])
        seconds = perf_counter() - started
        best_epoch = history["best_epoch"] if early_stopping else candidate["refit_epochs"]
        network.cpu().eval()
        with torch.inference_mode():
            pred = network(torch.from_numpy(v))[:, 0].numpy().astype(np.float64)
            train_pred = network(torch.from_numpy(x))[:, 0].numpy().astype(np.float64)
    else:
        from .objectives import fit_estimator

        model, _ = fit_estimator(model_name, feature_set, candidate["params"], x, y, ids, seed=seed)
        seconds = perf_counter() - started
        pred, train_pred = model.predict(v), model.predict(x)
    metrics = calculate_metrics(target, pred)
    return {"train_mae": calculate_metrics(y, train_pred)["mae"], "mae": metrics["mae"], "rmse": metrics["rmse"],
            "r2": metrics["r2"], "training_time": seconds, "best_epoch": best_epoch}
