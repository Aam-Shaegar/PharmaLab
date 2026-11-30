import fcntl
import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, ParameterGrid
from threadpoolctl import threadpool_limits

from ..split_files import sha256_path
from .artifacts import load_model, save_model, write_json
from .cross_validation import validate_cv_folds
from .evaluator import benchmark_inference, evaluate_model, prediction_table
from .metrics import mae
from .model_registry import get_model, get_parameter_grid
from .preprocessing import build_model_pipeline


class CandidateSearchError(ValueError):
    def __init__(self, failures: list[dict]):
        self.failures = failures
        super().__init__("Ни одна конфигурация не прошла подбор и переобучение на Train")


def train_model(model_name: str, feature_set: str, params: dict, X_train: np.ndarray,
                y_train: np.ndarray, *, seed: int = 42, config: dict | None = None):
    estimator = get_model(model_name, params, seed, config=config)
    pipeline = build_model_pipeline(estimator, model_name, feature_set)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return pipeline.fit(X_train, y_train)


def _prefixed(params: dict) -> dict:
    return {f"model__{key}": values for key, values in params.items()}


def _model_params(params: dict) -> dict:
    return {key.removeprefix("model__"): value for key, value in params.items()}


def _fit_search(pipeline, grid, X, y, folds, *, refit=True):
    search = GridSearchCV(pipeline, param_grid=grid, scoring="neg_mean_absolute_error", cv=folds,
                          refit=refit, n_jobs=1, error_score="raise", return_train_score=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        search.fit(X, y)
    return search


def tune_model(model_name: str, feature_set: str, X_train: np.ndarray, y_train: np.ndarray,
               groups: np.ndarray, cv_folds: list, *, seed: int = 42, config: dict | None = None, mode="tune"):
    if mode not in {"baseline", "smoke", "tune"}:
        raise ValueError(f"Неизвестный режим обучения: {mode}")
    folds = [(np.sort(fit), valid) for fit, valid in cv_folds]
    validate_cv_folds(folds, np.arange(len(y_train)), groups)
    grid = _prefixed(get_parameter_grid(model_name, config=config))
    if mode != "tune":
        grid = {key: values[:1] for key, values in grid.items()}
    estimator = build_model_pipeline(get_model(model_name, {}, seed, config=config), model_name, feature_set)
    failures = []
    start = perf_counter()
    try:
        search = _fit_search(estimator, grid, X_train, y_train, folds)
    except (ValueError, RuntimeError, ArithmeticError, ConvergenceWarning) as exc:
        candidates = list(ParameterGrid(grid))
        if len(candidates) == 1:
            raise CandidateSearchError([{"params": _model_params(candidates[0]), "error": str(exc)}]) from exc
        survivors = []
        for params in candidates:
            singleton = {key: [value] for key, value in params.items()}
            try:
                trial = _fit_search(estimator, singleton, X_train, y_train, folds, refit=False)
            except Exception as error:
                failures.append({"params": _model_params(params), "error": str(error)})
            else:
                score = float(trial.cv_results_["mean_test_score"][0])
                survivors.append((score, singleton))
        while survivors:
            try:
                search = _fit_search(estimator, [candidate for _, candidate in survivors], X_train, y_train, folds)
            except (ValueError, RuntimeError, ArithmeticError, ConvergenceWarning) as error:
                winner = max(range(len(survivors)), key=lambda i: survivors[i][0])
                _, candidate = survivors.pop(winner)
                params = _model_params(next(iter(ParameterGrid(candidate))))
                failures.append({"params": params, "error": str(error)})
            else:
                break
        if not survivors:
            raise CandidateSearchError(failures) from exc
    search.search_time_seconds_ = perf_counter() - start - search.refit_time_
    search.failed_candidates_ = failures
    return search


def generate_oof_predictions(estimator, X_train: np.ndarray, y_train: np.ndarray, cv_folds: list) -> np.ndarray:
    predictions = np.full(len(y_train), np.nan)
    assigned = np.zeros(len(y_train), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for train_indices, val_indices in cv_folds:
            fit, valid = np.asarray(train_indices), np.asarray(val_indices)
            for idx in (fit, valid):
                if (idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or not len(idx)
                        or np.any(idx < 0) or np.any(idx >= len(y_train)) or len(np.unique(idx)) != len(idx)):
                    raise ValueError("Недопустимые позиционные индексы CV")
            if assigned[valid].any() or np.intersect1d(fit, valid).size or len(fit) + len(valid) != len(y_train):
                raise ValueError("Нарушена изоляция обучающих и отложенных объектов фолда")
            fit = np.sort(fit)
            trained = clone(estimator).fit(X_train[fit], y_train[fit])
            values = np.asarray(trained.predict(X_train[valid]))
            if values.shape != valid.shape or not np.isfinite(values).all():
                raise ValueError("Каждый объект OOF должен получить один конечный прогноз")
            predictions[valid] = values
            assigned[valid] = True
    if not assigned.all():
        raise ValueError("OOF не покрывает все строки Train")
    return predictions


def _search_table(search) -> pd.DataFrame:
    table = pd.DataFrame(search.cv_results_)
    table["params"] = table["params"].map(lambda p: json.dumps(_model_params(p), sort_keys=True))
    table["status"] = "success"
    table["cv_mae_mean"] = -table["mean_test_score"]
    table["cv_mae_std"] = table["std_test_score"]
    if search.failed_candidates_:
        errors = [{"params": json.dumps(row["params"], sort_keys=True), "status": "failed", "error": row["error"]}
                  for row in search.failed_candidates_]
        table = pd.concat([table, pd.DataFrame(errors)], ignore_index=True)
    return table


def _store_failures(directory: Path, failures: list[dict]) -> None:
    if failures:
        pd.DataFrame([{"params": json.dumps(row["params"], sort_keys=True), "error": row["error"]}
                      for row in failures]).to_csv(directory / "failures.csv", index=False)


def _train_artifact(model_name, data, config, metadata, draft: Path, destination: Path):
    from .development import features_from_smiles

    train_ids = np.asarray(data.train_ids)
    val_ids = np.asarray(data.validation_ids)
    if (len(train_ids) != len(data.y_train) or len(val_ids) != len(data.y_validation)
            or np.any(train_ids[1:] <= train_ids[:-1]) or np.intersect1d(train_ids, val_ids).size):
        raise ValueError("Ожидаются упорядоченные строки Train и независимый Validation")
    search = tune_model(model_name, data.feature_set, data.X_train, data.y_train, data.groups, data.folds,
                        config=config, mode=metadata["mode"], seed=metadata["random_seed"])
    _store_failures(draft, search.failed_candidates_)
    _search_table(search).to_csv(draft / "cv_results.csv", index=False)
    write_json(draft / "best_params.json", _model_params(search.best_params_))
    model = search.best_estimator_
    oof = generate_oof_predictions(model, data.X_train, data.y_train, data.folds)
    fold_ids = np.empty(len(oof), dtype=int)
    for i, (_, valid) in enumerate(data.folds):
        fold_ids[valid] = i
    prediction_table(train_ids, data.y_train, oof).assign(cv_fold=fold_ids).to_csv(
        draft / "oof_predictions.csv", index=False
    )
    validation = evaluate_model(model, data.X_validation, data.y_validation, val_ids)
    validation["predictions"].to_csv(draft / "validation_predictions.csv", index=False)
    train_mae = mae(data.y_train, model.predict(data.X_train))
    metrics = validation["metrics"]
    positions = np.argsort(val_ids)[:100]
    X_bench, smiles = data.X_validation[positions], np.asarray(data.validation_smiles)[positions]
    latency = benchmark_inference(model, X_bench)
    end_to_end = benchmark_inference(model, smiles, transform=lambda rows: features_from_smiles(rows, data.feature_set))
    save_model(model, metadata, draft)
    reloaded = load_model(draft)
    restored = reloaded.predict(data.X_validation)
    if not np.allclose(restored, validation["predictions"]["predicted_logs"], rtol=1e-7, atol=1e-8):
        raise ValueError("Прогнозы после сериализации расходятся с исходной моделью")
    result = {
        "model_name": model_name, "feature_set": data.feature_set, "feature_count": data.X_train.shape[1],
        "status": "success", "train_mae": train_mae, "cv_mae_mean": -float(search.best_score_),
        "cv_mae_std": float(search.cv_results_["std_test_score"][search.best_index_]),
        "oof_mae": mae(data.y_train, oof), "validation_mae": metrics["mae"], "validation_rmse": metrics["rmse"],
        "validation_r2": metrics["r2"], "validation_median_ae": metrics["median_absolute_error"],
        "validation_bias": metrics["mean_bias"], "generalization_gap": metrics["mae"] - train_mae,
        "search_time_seconds": search.search_time_seconds_, "fit_time_seconds": search.refit_time_,
        "inference_median_ms": latency["single_median_ms"], "inference_p95_ms": latency["single_p95_ms"],
        "inference_batch_size": latency["batch_size"], "inference_batch_median_ms": latency["batch_median_ms"],
        "inference_batch_p95_ms": latency["batch_p95_ms"], "smiles_inference_median_ms": end_to_end["single_median_ms"],
        "smiles_inference_p95_ms": end_to_end["single_p95_ms"], "smiles_batch_median_ms": end_to_end["batch_median_ms"],
        "smiles_batch_p95_ms": end_to_end["batch_p95_ms"], "model_size_bytes": (draft / "model.joblib").stat().st_size,
        "artifact_path": str(destination),
    }
    write_json(draft / "metrics.json", result)
    saved = json.loads((draft / "metadata.json").read_bytes())
    saved["output_sha256"] = {p.name: sha256_path(p) for p in sorted(draft.iterdir()) if p.name != "metadata.json"}
    write_json(draft / "metadata.json", saved)
    return result


def _validate_artifact(directory: Path, metadata: dict) -> dict:
    saved = json.loads((directory / "metadata.json").read_bytes())
    for key, value in metadata.items():
        if saved.get(key) != value:
            raise ValueError(f"Для возобновления требуется совпадение {key}")
    hashes = saved["output_sha256"]
    required = {"model.joblib", "best_params.json", "metrics.json", "cv_results.csv",
                "oof_predictions.csv", "validation_predictions.csv"}
    if set(hashes) not in (required, required | {"failures.csv"}) or saved["model_sha256"] != hashes["model.joblib"]:
        raise ValueError("Неполный манифест сохранённой модели")
    if any(sha256_path(directory / name) != checksum for name, checksum in hashes.items()):
        raise ValueError("Контрольная сумма результата эксперимента расходится с манифестом")
    return json.loads((directory / "metrics.json").read_bytes())


def run_experiment(model_name, data, *, config, provenance, output_dir, mode="tune", resume=False):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {**provenance, "experiment_version": config["experiment_version"], "split_method": config["split_method"],
                "random_seed": config["random_seed"], "training_device": "cpu", "test_evaluated": False,
                "mode": mode, "model_name": model_name, "feature_set": data.feature_set,
                "feature_count": data.X_train.shape[1]}
    with (output.parent / f".{output.name}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "metadata.json").is_file():
            if not resume:
                raise FileExistsError(f"Эксперимент уже сохранён в {output}")
            return _validate_artifact(output, metadata)
        failed = output / "failure.json"
        if failed.exists():
            previous = json.loads(failed.read_bytes())
            if not resume or any(previous.get(k) != v for k, v in metadata.items()):
                raise ValueError("Повтор после сбоя требует --resume и совпадения метаданных")
        with TemporaryDirectory(dir=output.parent) as temp, threadpool_limits(limits=config["model_threads"]):
            draft = Path(temp)
            try:
                result = _train_artifact(model_name, data, config, metadata, draft, output)
            except Exception as exc:
                if isinstance(exc, CandidateSearchError):
                    _store_failures(draft, exc.failures)
                if (draft / "failures.csv").exists():
                    (draft / "failures.csv").replace(output / "failures.csv")
                write_json(draft / "failure.json", {**metadata, "status": "failed", "error": str(exc)})
                (draft / "failure.json").replace(failed)
                raise
            if (output / "failures.csv").exists() and not (draft / "failures.csv").exists():
                (output / "failures.csv").unlink()
            for item in draft.iterdir():
                if item.name != "metadata.json":
                    item.replace(output / item.name)
            (draft / "metadata.json").replace(output / "metadata.json")
            failed.unlink(missing_ok=True)
            return result
