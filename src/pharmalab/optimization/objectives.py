import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ..dl.source import ExperimentSource
from ..ml.metrics import calculate_metrics
from ..ml.model_registry import get_model
from ..ml.preprocessing import build_model_pipeline
from ..schema import PROJECT_ROOT
from .search_spaces import suggest_parameters


def fit_mlp(architecture, params, X, y, ids, *, validation=None, seed=42, epochs=None, epoch_callback=None):
    import torch
    from ..dl.dataset import MolecularDataset, create_dataloader
    from ..dl.models.mlp import MolecularMLP
    from ..dl.reproducibility import set_global_seed
    from ..dl.trainer import fit_model

    config = json.loads((PROJECT_ROOT / "configs/mlp.json").read_bytes())
    config["optimizer"].update(learning_rate=params["learning_rate"], weight_decay=params["weight_decay"])
    config.update(loss_function=params["loss"], huber_delta=params.get("huber_delta", 1.))
    set_global_seed(seed, deterministic=True)
    model = MolecularMLP(X.shape[1], config["architectures"][architecture.removeprefix("mlp_")],
                         params["dropout"], params["activation"])
    loader = create_dataloader(MolecularDataset(X, y, ids), params["batch_size"], True, seed)
    hold = None if validation is None else create_dataloader(
        MolecularDataset(*validation), config["training"]["evaluation_batch_size"], False, seed)
    result = fit_model(model, loader, hold, config, torch.device("cpu"), epochs=epochs, epoch_callback=epoch_callback)
    return model, result


def fit_estimator(name, features, params, X, y, ids, *, validation=None, seed=42, epochs=None, epoch_callback=None):
    if not name.startswith("mlp_"):
        if params.get("n_neighbors", 1) > len(y):
            raise ValueError("Число соседей превышает число обучающих соединений")
        model = build_model_pipeline(get_model(name, params, seed), name, features)
        model.fit(X, y)
        return model, None
    from ..dl.experiment import MLPPredictor
    from ..dl.preprocessing import fit_preprocessor, transform_features

    scaler = fit_preprocessor(X, features)
    hold = None if validation is None else (transform_features(validation[0], scaler), *validation[1:])
    model, result = fit_mlp(name, params, transform_features(X, scaler), y, ids, validation=hold,
                            seed=seed, epochs=epochs, epoch_callback=epoch_callback)
    return MLPPredictor(model, scaler), result["best_epoch"]


def evaluate_folds(model_name, feature_set, params, arrays, folds, seed, *, trial=None):
    X, y, ids = arrays
    predictions = np.full(len(y), np.nan)
    fold_ids = np.full(len(y), -1, dtype=np.int8)
    results = []
    for index, (train, val) in enumerate(folds):
        if np.any(fold_ids[val] != -1) or np.intersect1d(train, val).size:
            raise ValueError("Нарушено разделение обучающей и контрольной частей CV")
        start = perf_counter()
        trial_seed = seed + index if model_name.startswith("mlp_") else seed
        with threadpool_limits(limits=4):
            hold = (X[val], y[val], ids[val])
            model, epoch = fit_estimator(model_name, feature_set, params, X[train], y[train], ids[train],
                                         validation=hold, seed=trial_seed)
            predictions[val] = model.predict(hold[0])
        metrics = calculate_metrics(y[val], predictions[val])
        fold_ids[val] = index
        results.append({"fold": index, "mae": metrics["mae"], "rmse": metrics["rmse"],
                        "fit_seconds": perf_counter() - start, "best_epoch": epoch})
        if trial is not None:
            trial.set_user_attr("folds", results)
    if np.any(fold_ids < 0) or not np.isfinite(predictions).all():
        raise ValueError("Неполное покрытие Train прогнозами OOF")
    summary = {"cv_mae_mean": float(np.mean([r["mae"] for r in results])),
               "cv_mae_std": float(np.std([r["mae"] for r in results])),
               "cv_rmse_mean": float(np.mean([r["rmse"] for r in results])), "folds": results,
               "best_epochs": [r["best_epoch"] for r in results] if model_name.startswith("mlp_") else [],
               "fit_seconds": sum(r["fit_seconds"] for r in results), "oof_mae": calculate_metrics(y, predictions)["mae"]}
    return summary, fold_ids, predictions


def classical_objective(trial, model_name: str, feature_set: str, cv_folds: list, *,
                        arrays=None, seed=42, predictions_dir=None) -> float:
    if arrays is None:
        arrays = ExperimentSource().training_arrays(feature_set)
    params = suggest_parameters(trial, model_name)
    result, folds, preds = evaluate_folds(model_name, feature_set, params, arrays, cv_folds, seed, trial=trial)
    trial.set_user_attr("parameters", params)
    for key, value in result.items():
        trial.set_user_attr(key, value)
    if predictions_dir is not None:
        from tempfile import NamedTemporaryFile

        folder = Path(predictions_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{trial.number}.npz"
        with NamedTemporaryFile(dir=folder, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, row_ids=arrays[2], cv_fold=folds, predicted_logs=preds)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return result["cv_mae_mean"]


def mlp_objective(trial, architecture: str, feature_set: str, cv_folds: list, **kwargs) -> float:
    return classical_objective(trial, "mlp_" + architecture.removeprefix("mlp_"), feature_set, cv_folds, **kwargs)
