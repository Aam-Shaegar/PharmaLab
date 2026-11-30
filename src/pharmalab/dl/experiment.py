import fcntl
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch

from ..ml.cross_validation import validate_cv_folds
from ..ml.development import features_from_smiles
from ..ml.evaluator import benchmark_inference, prediction_table
from ..ml.metrics import calculate_metrics
from ..split_files import sha256_path
from .checkpoints import CheckpointMismatch, atomic_path, save_checkpoint
from .dataset import MolecularDataset, create_dataloader
from .losses import get_loss_function
from .models.mlp import MolecularMLP
from .preprocessing import fit_preprocessor, transform_features
from .reproducibility import set_global_seed
from .trainer import fit_model, validate_one_epoch


@dataclass
class TrainData:
    X: np.ndarray
    y: np.ndarray
    row_ids: np.ndarray
    folds: list
    groups: np.ndarray | None = None

    def __post_init__(self):
        if (self.X.ndim != 2 or self.y.shape != (len(self.X),) or self.row_ids.shape != self.y.shape
                or len(self.folds) != 3):
            raise ValueError("Некорректные размеры Train или число фолдов")
        validate_cv_folds(self.folds, self.row_ids, self.row_ids if self.groups is None else self.groups)


@dataclass
class ValidationData:
    X: np.ndarray
    y: np.ndarray
    row_ids: np.ndarray
    smiles: np.ndarray


def _json(path, value):
    with atomic_path(path) as draft:
        draft.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, frame):
    with atomic_path(path) as draft:
        frame.to_csv(draft, index=False)


def _read(path):
    return json.loads(path.read_bytes())


def _read_predictions(path):
    return pd.read_csv(path, converters={k: float for k in ("actual_logs", "predicted_logs", "residual", "absolute_error")})


def _directory(cfg):
    return Path(cfg["run_dir"]) / cfg["architecture"] / cfg["feature_set"]


def _cv_dir(cfg):
    return _directory(cfg) / "cv" / cfg["loss_function"]


def _signature(cfg, fold_index, epochs):
    excluded = {"train", "run_dir", "resume", "provenance", "verbose"}
    policy = {k: v for k, v in cfg.items() if k not in excluded}
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    return {**cfg["provenance"], "training_policy_sha256": digest, "fold_index": fold_index, "epochs": epochs}


@contextmanager
def _writing(directory, signature):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        except (FileExistsError, ResumeError, CheckpointMismatch):
            raise
        except Exception as exc:
            _json(directory / "failure.json", {"status": "failed", "signature": signature, "error": str(exc)})
            raise


class ResumeError(ValueError):
    pass


def _completed(directory, signature, resume):
    path = directory / "metadata.json"
    if path.exists():
        if not resume:
            raise FileExistsError(f"Эксперимент уже завершён: {directory}")
        metadata = _read(path)
        if metadata["signature"] != signature:
            raise ResumeError("Контрольные суммы или параметры эксперимента изменились")
        for name, digest in metadata["output_sha256"].items():
            if sha256_path(directory / name) != digest:
                raise ResumeError(f"Изменился файл {directory / name}")
        return _read(directory / "metrics.json")
    failed = directory / "failure.json"
    if failed.is_file() and (not resume or _read(failed)["signature"] != signature):
        raise ResumeError(f"Для продолжения {directory} нужны --resume и прежние параметры")
    return None


def _publish(directory, signature, metadata):
    hashes = {p.name: sha256_path(p) for p in sorted(directory.iterdir())
              if p.is_file() and not p.name.startswith(".") and p.name not in ("metadata.json", "failure.json")}
    _json(directory / "metadata.json", {**metadata, "signature": signature, "output_sha256": hashes})
    (directory / "failure.json").unlink(missing_ok=True)


def _model_config(cfg):
    return {"input_dim": int(cfg["train"].X.shape[1]), "hidden_dims": cfg["architectures"][cfg["architecture"]],
            "dropout": cfg["dropout"]}


def _meta(cfg, model, seed):
    return {**cfg["provenance"], "architecture": cfg["architecture"], "feature_set": cfg["feature_set"],
            "feature_count": int(cfg["train"].X.shape[1]),
            "hidden_dims": cfg["architectures"][cfg["architecture"]], "loss_function": cfg["loss_function"],
            "parameter_count": sum(p.numel() for p in model.parameters()), "random_seed": seed, "device": str(cfg["device"]),
            "torch_version": str(torch.__version__), "experiment_version": cfg["experiment_version"],
            "split_method": cfg["split_method"], "cpu_threads": cfg["cpu_threads"], "test_evaluated": False}


def _loader(X, y, ids, prep, cfg, seed, train=False):
    dataset = MolecularDataset(transform_features(X, prep), y, ids)
    name = "batch_size" if train else "evaluation_batch_size"
    return create_dataloader(dataset, cfg["training"][name], train, seed)


def _fit(cfg, fit, hold, directory, epochs, fold_index, signature):
    train = cfg["train"]
    device = torch.device(cfg["device"])
    seed = cfg["seed"] + (fold_index or 0)
    set_global_seed(seed, cfg["deterministic"])
    torch.set_num_threads(cfg["cpu_threads"])
    X, y, ids = train.X[fit], train.y[fit], train.row_ids[fit]
    start = perf_counter()
    prep = fit_preprocessor(X, cfg["feature_set"])
    training = _loader(X, y, ids, prep, cfg, seed, train=True)
    validation = None if hold is None else _loader(train.X[hold], train.y[hold], train.row_ids[hold], prep, cfg, seed)
    model = MolecularMLP(**_model_config(cfg)).to(device)
    loss = get_loss_function(cfg["loss_function"], cfg["huber_delta"])
    preparation_seconds = perf_counter() - start
    result = fit_model(model, training, validation, cfg, device, criterion=loss, epochs=epochs, checkpoint_dir=directory,
                       signature=signature, resume=cfg.get("resume", False))
    result["fit_time_seconds"] += preparation_seconds
    _csv(directory / "training_history.csv", pd.DataFrame(result["history"]))
    return model, prep, validation, result


def run_cv_fold(experiment_config: dict, fold_index: int) -> dict:
    cfg = experiment_config
    train = cfg["train"]
    if type(fold_index) is not int or not 0 <= fold_index < len(train.folds):
        raise ValueError("Недопустимый номер фолда")
    directory = _cv_dir(cfg) / f"fold_{fold_index}"
    epochs = cfg["training"]["max_epochs"]
    signature = _signature(cfg, fold_index, epochs)
    with _writing(directory, signature):
        if cfg.get("verbose", False):
            print(f"Fold {fold_index + 1}/{len(train.folds)}", flush=True)
        prior = _completed(directory, signature, cfg.get("resume", False))
        if prior is not None:
            return prior
        fit, hold = train.folds[fold_index]
        model, _, validation, result = _fit(cfg, fit, hold, directory, epochs, fold_index, signature)
        scores = validate_one_epoch(model, validation, get_loss_function(cfg["loss_function"], cfg["huber_delta"]),
                                    torch.device(cfg["device"]))
        if not np.array_equal(scores.pop("row_ids"), train.row_ids[hold]):
            raise ValueError("Перемешаны строки контрольного фолда")
        predicted = scores.pop("predictions")
        frame = prediction_table(train.row_ids[hold], train.y[hold], predicted).assign(cv_fold=fold_index)
        _csv(directory / "validation_predictions.csv", frame)
        metrics = {**scores, "fold_index": fold_index, "best_epoch": result["best_epoch"],
                   "epochs_trained": len(result["history"]), "fit_time_seconds": result["fit_time_seconds"]}
        _json(directory / "metrics.json", metrics)
        _publish(directory, signature, _meta(cfg, model, cfg["seed"] + fold_index))
        return metrics


def run_cross_validation(experiment_config: dict) -> dict:
    cfg = experiment_config
    train = cfg["train"]
    directory = _cv_dir(cfg)
    signature = _signature(cfg, "cv", cfg["training"]["max_epochs"])
    with _writing(directory, signature):
        summaries, frames = [], []
        for index in range(len(train.folds)):
            summaries.append(run_cv_fold(cfg, index))
            frames.append(_read_predictions(directory / f"fold_{index}" / "validation_predictions.csv"))
        result = pd.concat(frames).set_index("row_id")
        if not result.index.is_unique or not result.index.sort_values().equals(pd.Index(np.sort(train.row_ids))) or not np.array_equal(
            result.loc[train.row_ids, "actual_logs"], train.y
        ):
            raise ValueError("OOF-прогнозы не совпадают с исходными row_id и LogS")
        _csv(directory / "oof_predictions.csv", result.sort_index().reset_index())
        oof = calculate_metrics(train.y, result.loc[train.row_ids, "predicted_logs"].to_numpy())
        epochs = [int(s["best_epoch"]) for s in summaries]
        metrics = {"architecture": cfg["architecture"], "feature_set": cfg["feature_set"], "loss_function": cfg["loss_function"],
                   "best_epochs": epochs, "refit_epochs": int(np.median(epochs)),
                   "cv_mae_mean": float(np.mean([s["mae"] for s in summaries])),
                   "cv_mae_std": float(np.std([s["mae"] for s in summaries])),
                   "cv_rmse_mean": float(np.mean([s["rmse"] for s in summaries])), "oof_mae": oof["mae"],
                   "fit_time_seconds": sum(s["fit_time_seconds"] for s in summaries)}
        _json(directory / "metrics.json", metrics)
        (directory / "failure.json").unlink(missing_ok=True)
        return metrics


def select_loss_function(cv_results: list[dict]) -> dict:
    if not cv_results or len({(r["architecture"], r["feature_set"]) for r in cv_results}) != 1:
        raise ValueError("Нужны результаты CV для одной архитектуры и одного набора признаков")
    order = {"mse": 0, "huber": 1}
    if (len({r["loss_function"] for r in cv_results}) != len(cv_results) or
            any(r["loss_function"] not in order or not np.isfinite([r["cv_mae_mean"], r["cv_rmse_mean"]]).all()
                for r in cv_results)):
        raise ValueError("Некорректные результаты сравнения функций потерь")
    best = min(cv_results, key=lambda r: (r["cv_mae_mean"], r["cv_rmse_mean"], order[r["loss_function"]]))
    return {**best, "search_time_seconds": sum(r["fit_time_seconds"] for r in cv_results)}


def _refit(cfg, epochs, directory, signature):
    model, prep, _, result = _fit(cfg, slice(None), None, directory, epochs, None, signature)
    model.cpu().eval()
    save_checkpoint(model.state_dict(), directory / "model.pt")
    _json(directory / "model_config.json", _model_config(cfg))
    with atomic_path(directory / "preprocessor.joblib") as draft:
        joblib.dump(prep, draft)
    return model, prep, result


def refit_model(selected_config: dict, epochs: int) -> torch.nn.Module:
    directory = _directory(selected_config) / "final"
    signature = _signature(selected_config, "final", epochs)
    with _writing(directory, signature):
        return _refit(selected_config, epochs, directory, signature)[0]


class MLPPredictor:
    def __init__(self, model, preprocessor):
        self.model = model.cpu().eval()
        self.preprocessor = preprocessor

    @torch.inference_mode()
    def predict(self, X):
        values = transform_features(X, self.preprocessor)
        return self.model(torch.from_numpy(values))[:, 0].numpy().astype(np.float64)


def load_predictor(directory: Path) -> MLPPredictor:
    directory = Path(directory)
    metadata = _read(directory / "metadata.json")
    names = ("model_config.json", "preprocessor.joblib", "model.pt")
    for name in names:
        if sha256_path(directory / name) != metadata["output_sha256"][name]:
            raise ValueError(f"Контрольная сумма {name} расходится с манифестом")
    return _restore_predictor(directory)


def _restore_predictor(directory):
    model = MolecularMLP(**_read(directory / "model_config.json"))
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True), strict=True)
    return MLPPredictor(model, joblib.load(directory / "preprocessor.joblib"))


def run_final(experiment_config: dict, selected_result: dict, validation) -> dict:
    cfg = experiment_config
    for name in ("architecture", "feature_set", "loss_function"):
        if selected_result[name] != cfg[name]:
            raise ValueError("Параметры финального обучения расходятся с результатом CV")
    epochs = selected_result["refit_epochs"]
    directory = _directory(cfg) / "final"
    signature = {**_signature(cfg, "final", epochs), "cv_result": selected_result}
    with _writing(directory, signature):
        prior = _completed(directory, signature, cfg.get("resume", False))
        if prior is not None:
            return prior
        model, prep, result = _refit(cfg, epochs, directory, signature)
        train = cfg["train"]
        val = validation() if callable(validation) else validation
        if (np.intersect1d(train.row_ids, val.row_ids).size or np.unique(val.row_ids).size != len(val.row_ids)
                or val.y.shape != (len(val.row_ids),)
                or len(val.X) != len(val.y) or len(val.smiles) != len(val.y)):
            raise ValueError("Некорректный состав основной Validation")
        predictor = MLPPredictor(model, prep)
        restored = _restore_predictor(directory)
        torch.set_num_threads(cfg["cpu_threads"])
        pred = predictor.predict(val.X)
        if not np.allclose(pred, restored.predict(val.X), rtol=1e-6, atol=1e-6):
            raise ValueError("Загруженные веса и scaler не воспроизвели прогнозы")
        table = prediction_table(val.row_ids, val.y, pred)
        _csv(directory / "validation_predictions.csv", table.sort_values("row_id"))
        oof_path = _cv_dir(cfg) / "oof_predictions.csv"
        with atomic_path(directory / "oof_predictions.csv") as draft:
            draft.write_bytes(oof_path.read_bytes())
        scores = calculate_metrics(val.y, pred)
        train_mae = calculate_metrics(train.y, predictor.predict(train.X))["mae"]
        positions = np.argsort(val.row_ids)[:100]
        latency = benchmark_inference(predictor, val.X[positions])
        smiles_latency = benchmark_inference(predictor, np.asarray(val.smiles)[positions],
                                             transform=lambda s: features_from_smiles(s, cfg["feature_set"]))
        names = ("model.pt", "model_config.json", "preprocessor.joblib")
        size = sum((directory / n).stat().st_size for n in names)
        meta = {**_meta(cfg, model, cfg["seed"]), "refit_epochs": epochs, "best_epochs": selected_result["best_epochs"],
                "model_sha256": sha256_path(directory / "model.pt")}
        metrics = {**selected_result, "model_name": f"mlp_{cfg['architecture']}", "feature_count": train.X.shape[1],
                   "status": "success", "parameter_count": meta["parameter_count"], "train_mae": train_mae,
                   "validation_mae": scores["mae"], "validation_rmse": scores["rmse"], "validation_r2": scores["r2"],
                   "validation_median_ae": scores["median_absolute_error"], "validation_bias": scores["mean_bias"],
                   "generalization_gap": scores["mae"] - train_mae, "fit_time_seconds": result["fit_time_seconds"],
                   "search_time_seconds": selected_result.get("search_time_seconds", selected_result["fit_time_seconds"]),
                   "model_size_bytes": size, "weights_size_bytes": (directory / "model.pt").stat().st_size,
                   "inference_median_ms": latency["single_median_ms"], "inference_p95_ms": latency["single_p95_ms"],
                   "inference_batch_size": latency["batch_size"], "inference_batch_median_ms": latency["batch_median_ms"],
                   "inference_batch_p95_ms": latency["batch_p95_ms"], "smiles_inference_median_ms": smiles_latency["single_median_ms"],
                   "smiles_inference_p95_ms": smiles_latency["single_p95_ms"],
                   "smiles_batch_median_ms": smiles_latency["batch_median_ms"], "smiles_batch_p95_ms": smiles_latency["batch_p95_ms"],
                   "artifact_path": str(directory)}
        _json(directory / "metrics.json", metrics)
        _publish(directory, signature, meta)
        return metrics
