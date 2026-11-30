import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib.externals.loky import ProcessPoolExecutor
from joblib.externals.loky.backend import get_context
from threadpoolctl import threadpool_limits

from ..dataset import load_split
from ..dl.source import ExperimentSource
from ..features import FEATURE_NAMES
from ..ml.artifacts import load_model, write_json
from ..ml.development import features_from_smiles
from ..ml.evaluator import benchmark_inference, prediction_table
from ..ml.metrics import calculate_metrics
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path
from .prediction_data import aligned_predictions, fold_series, optimized_candidates, publish_directory, read_json, reference_targets


class MolecularEnsembleRegressor:
    def __init__(self, models, weights):
        self.models = tuple(models)
        self.weights = np.asarray(weights, dtype=np.float64).copy()
        if (not self.models or self.weights.shape != (len(self.models),) or not np.isfinite(self.weights).all()
                or np.any(self.weights < 0) or not np.isclose(self.weights.sum(), 1, rtol=0, atol=1e-12)):
            raise ValueError("Нужны неотрицательные веса с суммой 1 и отдельным весом для каждой модели")
        self.weights.flags.writeable = False

    def _average(self, predictions, count):
        values = np.stack(predictions, axis=1)
        if values.shape != (count, len(self.models)) or not np.isfinite(values).all():
            raise ValueError("Участники ансамбля должны вернуть один конечный прогноз на молекулу")
        return values @ self.weights

    def predict(self, smiles):
        if isinstance(smiles, str):
            smiles = [smiles]
        if all(isinstance(m, _ArtifactModel) for m in self.models):
            feature_sets = {m.feature_set for m in self.models}
            if "combined" in feature_sets or len(feature_sets) > 1:
                return self.predict_combined(features_from_smiles(smiles, "combined"))
            features = features_from_smiles(smiles, self.models[0].feature_set)
            predictions = [m.predict_features(features) for m in self.models]
        else:
            predictions = [m.predict(smiles) for m in self.models]
        return self._average(predictions, len(smiles))

    def predict_combined(self, features):
        predictions = []
        for model in self.models:
            matrix = features
            if model.feature_set == "descriptors":
                matrix = features[:, :len(FEATURE_NAMES)]
            elif model.feature_set == "morgan":
                matrix = features[:, len(FEATURE_NAMES):]
            predictions.append(model.predict_features(matrix))
        return self._average(predictions, len(features))


def choose_weights(oof, actual, folds, step=.1):
    if not np.isfinite(step) or not 0 < step <= 1:
        raise ValueError("Недопустимый шаг сетки весов")
    units = round(1 / step)
    if not np.isclose(units * step, 1) or oof.ndim != 2 or not 1 <= oof.shape[1] <= 3:
        raise ValueError("Сетка должна покрывать симплекс для одной, двух или трёх моделей")
    y = np.asarray(actual, dtype=np.float64)
    fold_ids = np.asarray(folds)
    if (y.shape != (len(oof),) or fold_ids.shape != y.shape or not np.isfinite(oof).all()
            or not np.isfinite(y).all() or set(np.unique(fold_ids)) != {0, 1, 2}):
        raise ValueError("Матрица OOF и метки должны покрывать все три фолда")
    def grid(remaining, count):
        if count == 1:
            yield (remaining,)
        else:
            for share in range(remaining, -1, -1):
                for tail in grid(remaining - share, count - 1):
                    yield (share, *tail)
    best_score, best = np.inf, None
    for shares in grid(units, oof.shape[1]):
        weights = np.array(shares, dtype=np.float64) / units
        errors = np.abs(oof @ weights - y)
        score = np.mean([errors[fold_ids == f].mean() for f in range(3)])
        if score < best_score:
            best_score, best = score, weights
    return best


def _load_member(directory):
    info = read_json(directory / "metadata.json")
    if (directory / "model.pt").is_file():
        import torch
        from ..dl.experiment import load_predictor

        torch.set_num_threads(info.get("cpu_threads", 4))
        model = load_predictor(directory)
    else:
        model = load_model(directory)
    return model


def _start_member(directory):
    global _worker_member, _worker_threads
    _worker_threads = threadpool_limits(limits=4)
    _worker_member = _load_member(directory)


def _worker_predict(features):
    return _worker_member.predict(features)


class _ArtifactModel:
    def __init__(self, reference, directory, stack):
        self.feature_set = reference["feature_set"]
        for name, expected in reference["sha256"].items():
            if sha256_path(directory / name) != expected:
                raise ValueError(f"Контрольная сумма артефакта изменилась: {directory / name}")
        self.worker = None
        native = (directory / "model.pt").is_file() or reference["model_name"] in ("xgboost", "lightgbm")
        if sys.platform == "darwin" and native:
            self.worker = stack.enter_context(ProcessPoolExecutor(max_workers=1, context=get_context("loky"),
                                              initializer=_start_member, initargs=(directory,)))
        else:
            self.model = _load_member(directory)

    def predict_features(self, features):
        if self.worker is not None:
            return self.worker.submit(_worker_predict, features).result()
        return self.model.predict(features)


@contextmanager
def load_ensemble(path):
    path = Path(path)
    if path.is_dir():
        path = path / "ensemble_config.json"
    cfg = read_json(path)
    if "strategies" in cfg:
        path = path.parent / cfg["strategies"][cfg["default"]]
        cfg = read_json(path)
    base = path.parent
    for name in ("weights.json", "model_references.json"):
        if sha256_path(base / name) != cfg["sha256"][name]:
            raise ValueError(f"Изменился состав или веса ансамбля: {name}")
    refs = read_json(base / "model_references.json")
    weights = read_json(base / "weights.json")
    if [r["model_id"] for r in refs] != weights["model_ids"]:
        raise ValueError("Порядок моделей расходится с порядком коэффициентов")
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=4))
        models = [_ArtifactModel(r, (base / r["directory"]).resolve(), stack) for r in refs]
        yield MolecularEnsembleRegressor(models, weights["weights"])


def _model_reference(model, directory):
    path = model.model_dir
    names = (["model.pt", "model_config.json", "preprocessor.joblib", "metadata.json"] if (path / "model.pt").is_file()
             else ["model.joblib", "metadata.json"])
    return {"model_id": model.model_id, "model_name": model.model_name, "feature_set": model.feature_set,
            "model_family": model.family, "directory": os.path.relpath(path, directory),
            "sha256": {name: sha256_path(path / name) for name in names}}


def run_ensemble(config, artifacts, reports):
    with publish_directory(artifacts / "ensemble") as draft:
        return _build_ensemble(config, artifacts, reports, draft)


def _build_ensemble(config, artifacts, reports, directory):
    source = ExperimentSource()
    train = reference_targets(source, "train")
    fold = fold_series(source)
    members = sorted(optimized_candidates(artifacts, reports), key=lambda m: (m.cv_mae, m.model_name, m.feature_set))
    members = members[:config["ensemble"]["max_models"]]
    if not 1 <= len(members) <= 3 or len({m.family for m in members}) != len(members):
        raise ValueError("Ансамбль должен использовать до трёх различных семейств")
    oof = np.column_stack([aligned_predictions(m.directory, "oof_predictions.csv", train, fold) for m in members])
    start = perf_counter()
    strategies = {"uniform": np.full(len(members), 1 / len(members)),
                  "weighted": choose_weights(oof, train, fold, config["ensemble"]["weight_step"])}
    selection_seconds = perf_counter() - start
    for strategy, weights in strategies.items():
        target = directory / strategy
        target.mkdir(parents=True, exist_ok=True)
        refs = [_model_reference(m, target) for m in members]
        write_json(target / "model_references.json", refs)
        write_json(target / "weights.json", {"model_ids": [m.model_id for m in members], "weights": weights.tolist()})
        write_json(target / "ensemble_config.json", {"strategy": strategy, "selection": "mean_fold_mae", **source.provenance,
                   "sha256": {f: sha256_path(target / f) for f in ("weights.json", "model_references.json")}})
    x_val, y_val, ids = load_split("validation", "combined", processed_dir=source.processed, lock_path=source.lock_path)
    actual = pd.Series(y_val, index=pd.Index(ids, name="row_id"))
    if not actual.index.equals(source.rows["validation"].index):
        raise ValueError("Состав Validation отличается от назначений")
    smiles = source.rows["validation"].loc[actual.index, "canonical_smiles"].to_numpy()
    validation = np.column_stack([aligned_predictions(m.directory, "validation_predictions.csv", actual) for m in members])
    scores = {}
    wide_oof = pd.DataFrame({"row_id": train.index, "actual_logs": train.to_numpy(), "cv_fold": fold.to_numpy()})
    wide_validation = pd.DataFrame({"row_id": ids, "actual_logs": y_val})
    for strategy, weights in strategies.items():
        target = directory / strategy
        p, v = oof @ weights, validation @ weights
        wide_oof[f"predicted_{strategy}"] = p
        wide_validation[f"predicted_{strategy}"] = v
        oof_frame = prediction_table(train.index, train.to_numpy(), p).assign(cv_fold=fold.to_numpy(),
                                                                              ensemble_disagreement=oof.std(axis=1))
        validation_frame = prediction_table(ids, y_val, v).assign(ensemble_disagreement=validation.std(axis=1))
        oof_frame.to_csv(target / "oof_predictions.csv", index=False)
        validation_frame.to_csv(target / "validation_predictions.csv", index=False)
        folds = [calculate_metrics(train[fold.eq(k)], p[fold.eq(k)]) for k in range(3)]
        val = calculate_metrics(y_val, v)
        with load_ensemble(target) as loaded:
            if not np.allclose(loaded.predict(smiles), v, rtol=1e-5, atol=2e-5):
                raise ValueError("Прогноз ансамбля по исходным SMILES отличается от сохранённой Validation")
            class ReadyFeatures:
                predict = staticmethod(loaded.predict_combined)
            inference = benchmark_inference(ReadyFeatures, x_val)
            smiles_inference = benchmark_inference(loaded, smiles)
        ref_files = {m.model_dir / f for m in members for f in _model_reference(m, target)["sha256"]}
        storage = sum(p.stat().st_size for p in ref_files) + sum((target / name).stat().st_size for name in
                                                                ("ensemble_config.json", "weights.json", "model_references.json"))
        used_features = {m.feature_set for m in members}
        width = x_val.shape[1] if len(used_features) > 1 or "combined" in used_features else (len(FEATURE_NAMES)
                                                               if "descriptors" in used_features else x_val.shape[1] - len(FEATURE_NAMES))
        config_path = artifacts / "ensemble" / strategy / "ensemble_config.json"
        scores[strategy] = {"model_name": f"ensemble_{strategy}", "model_family": "ensemble", "feature_set": "mixed",
                            "feature_count": width, "cv_mae_mean": float(np.mean([f["mae"] for f in folds])),
                            "cv_rmse_mean": float(np.mean([f["rmse"] for f in folds])), "fold_metrics": folds,
                            "oof_mae": calculate_metrics(train, p)["mae"], "validation_mae": val["mae"],
                            "validation_rmse": val["rmse"], "validation_r2": val["r2"],
                            "validation_median_ae": val["median_absolute_error"], "validation_bias": val["mean_bias"],
                            "status": "success", "test_evaluated": False, "fit_time_seconds": selection_seconds,
                            "inference_p95_ms": inference["single_p95_ms"], "smiles_inference_p95_ms": smiles_inference["single_p95_ms"],
                            "inference_median_ms": inference["single_median_ms"], "smiles_inference_median_ms": smiles_inference["single_median_ms"],
                            "model_size_bytes": storage, "artifact_path": str(config_path.relative_to(PROJECT_ROOT)
                                                                              if config_path.is_relative_to(PROJECT_ROOT) else config_path)}
        write_json(target / "metrics.json", scores[strategy])
        write_json(target / "metadata.json", {**source.provenance, "test_evaluated": False,
                   "output_sha256": {n: sha256_path(target / n) for n in ("ensemble_config.json", "weights.json",
                                     "model_references.json", "oof_predictions.csv", "validation_predictions.csv", "metrics.json")}})
    wide_oof["ensemble_disagreement"] = oof.std(axis=1)
    wide_validation["ensemble_disagreement"] = validation.std(axis=1)
    wide_oof.to_csv(directory / "oof_predictions.csv", index=False)
    wide_validation.to_csv(directory / "validation_predictions.csv", index=False)
    write_json(directory / "model_references.json", [_model_reference(m, directory) for m in members])
    write_json(directory / "weights.json", {k: dict(zip([m.model_id for m in members], w.tolist(), strict=True))
                                            for k, w in strategies.items()})
    write_json(directory / "metrics.json", scores)
    write_json(directory / "ensemble_config.json", {"default": "weighted",
               "strategies": {k: f"{k}/ensemble_config.json" for k in strategies}, **source.provenance})
    return scores
