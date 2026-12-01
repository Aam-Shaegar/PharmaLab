from pathlib import Path

import numpy as np
import pandas as pd

from ..dl.source import ExperimentSource
from ..ml.prediction import predict_solubility
from ..optimization.prediction_data import aligned_predictions, fold_series, read_json, reference_targets
from ..optimization.ranking import shortlist
from ..split_files import sha256_path


def _artifact(root, path):
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root / "artifacts"):
        raise ValueError(f"Файл кандидата находится вне каталога артефактов: {path}")
    return resolved


def _verify_files(root, directory, recorded, names):
    files = set()
    for name in names:
        path = _artifact(root, directory / name)
        if name not in recorded or not path.is_file() or sha256_path(path) != recorded[name]:
            raise ValueError(f"Контрольная сумма файла кандидата не совпала: {path}")
        files.add(path)
    return files


def _model_files(root, model_dir, info):
    files = {model_dir / "metadata.json"}
    if (model_dir / "model.pt").is_file():
        outputs = info["output_sha256"]
        if outputs["model.pt"] != info["model_sha256"]:
            raise ValueError("Различаются контрольные суммы весов MLP")
        files.update(_verify_files(root, model_dir, outputs, ("model.pt", "model_config.json", "preprocessor.joblib")))
    else:
        files.update(_verify_files(root, model_dir, {"model.joblib": info["model_sha256"]}, ["model.joblib"]))
    return files


def _collect(root, record, board, provenance, parents=()):
    model_id = record.model_id
    if model_id in parents:
        raise ValueError(f"Циклическая ссылка моделей: {model_id}")
    model_file = _artifact(root, record.artifact_path)
    model_dir = model_file.parent
    ensemble = record.model_family == "ensemble"
    tuned = record.origin == "stage12" and not ensemble
    directory = model_dir.parent if tuned else model_dir
    meta = read_json(directory / "metadata.json")
    if meta["test_evaluated"] is not False or any(meta.get(k) != v for k, v in provenance.items()):
        raise ValueError(f"Происхождение данных расходится с протоколом: {model_id}")
    outputs = meta["output_sha256"]
    files = _verify_files(root, directory, outputs, ("metrics.json", "oof_predictions.csv", "validation_predictions.csv"))
    files.add(directory / "metadata.json")
    member_oof = []
    if ensemble:
        files.update(_verify_files(root, directory, outputs, ("ensemble_config.json", "weights.json", "model_references.json")))
        config = read_json(model_file)
        files.update(_verify_files(root, directory, config["sha256"], ("weights.json", "model_references.json")))
        weights = read_json(directory / "weights.json")
        members = read_json(directory / "model_references.json")
        ids = [r["model_id"] for r in members]
        coefficients = np.asarray(weights["weights"], dtype=np.float64)
        if (len(ids) != len(set(ids)) or ids != weights["model_ids"] or coefficients.shape != (len(ids),)
                or not np.isfinite(coefficients).all() or (coefficients < 0).any()
                or not np.isclose(coefficients.sum(), 1, atol=1e-12, rtol=0)):
            raise ValueError("Состав и коэффициенты ансамбля несогласованны")
        for member, coefficient in zip(members, coefficients, strict=True):
            dependency = _collect(root, board.loc[member["model_id"]], board, provenance, parents + (model_id,))
            path = _artifact(root, directory / member["directory"])
            if path != root / dependency["model_dir"]:
                raise ValueError("Путь к участнику ансамбля расходится с его артефактом в рейтинге")
            files.update(_verify_files(root, path, member["sha256"], member["sha256"]))
            files.update(root / name for name in dependency["artifact_files"])
            member_oof.append({"id": dependency["id"], "oof_path": dependency["oof_path"], "weight": float(coefficient)})
    else:
        model_meta = read_json(model_dir / "metadata.json")
        if model_meta.get("feature_set") != record.feature_set or model_meta.get("test_evaluated") is not False:
            raise ValueError(f"Манифест модели расходится с рейтингом: {model_id}")
        inference = _model_files(root, model_dir, model_meta)
        if model_file not in inference:
            raise ValueError(f"В рейтинге указан другой файл модели: {model_id}")
        if tuned:
            names = [str(path.relative_to(directory)) for path in inference]
            _verify_files(root, directory, outputs, names)
        files.update(inference)
    metrics = read_json(directory / "metrics.json")
    if metrics["model_name"] != record.model_name or metrics["feature_set"] != record.feature_set:
        raise ValueError(f"Метрики принадлежат другой модели: {model_id}")
    if not np.isclose(metrics["validation_mae"], record.validation_mae, atol=1e-9, rtol=0):
        raise ValueError(f"Метрика модели расходится с рейтингом: {model_id}")
    performance_fields = ("fit_time_seconds", "inference_p95_ms", "smiles_inference_p95_ms", "model_size_bytes")
    return {
        "id": model_id, "roles": [], "family": record.model_family, "model_name": record.model_name,
        "feature_set": record.feature_set, "model_dir": str(model_dir.relative_to(root)),
        "artifact_files": sorted(str(path.relative_to(root)) for path in files),
        "oof_path": str((directory / "oof_predictions.csv").relative_to(root)),
        "validation_path": str((directory / "validation_predictions.csv").relative_to(root)),
        "member_oof": member_oof, "validation_mae": float(record.validation_mae),
        "validation_rmse": float(record.validation_rmse), "cv_mae": float(record.cv_mae),
        "oof_mae": float(record.oof_mae), "group_macro_mae": float(record.group_macro_mae),
        "performance": {k: metrics[k] for k in performance_fields},
    }


def tabular_candidates(root: Path) -> list[dict]:
    root = Path(root).resolve()
    source = ExperimentSource(root)
    ranked = pd.read_csv(root / "reports/optimization/final_leaderboard.csv")
    if not ranked.model_id.is_unique:
        raise ValueError("В итоговом рейтинге повторяются идентификаторы моделей")
    selected = shortlist(ranked)
    recorded = pd.read_csv(root / "reports/optimization/shortlist.csv")
    roles = ["best_classical", "best_mlp", "best_ensemble", "lightweight"]
    if (set(selected.role) != set(roles) or len(recorded) != len(roles)
            or not selected[["role", "model_id"]].equals(recorded[["role", "model_id"]])):
        raise ValueError("Короткий список этапа 12 расходится с зафиксированным правилом выбора")
    chosen = []
    for baseline in ("dummy_median", "esol_refit"):
        row = ranked.loc[ranked.selection_eligible & ranked.model_name.eq(baseline)]
        if len(row) != 1:
            raise ValueError(f"Не найден единственный базовый кандидат: {baseline}")
        chosen.append((baseline, row.iloc[0].model_id))
    chosen.extend(zip(selected.role, selected.model_id, strict=True))
    board = ranked.set_index("model_id", drop=False)
    by_artifact = {}
    for role, model_id in chosen:
        row = board.loc[model_id]
        key = _artifact(root, row.artifact_path)
        if key not in by_artifact:
            by_artifact[key] = _collect(root, row, board, source.provenance)
        by_artifact[key]["roles"].append(role)
    return list(by_artifact.values())


def predict_tabular(root: Path, candidate: dict, ids, smiles) -> np.ndarray:
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or len(np.unique(ids)) != len(ids):
        raise ValueError("Для прогноза нужны уникальные целочисленные row_id")
    structures = list(smiles)
    if len(ids) != len(structures) or not structures:
        raise ValueError("Для каждого row_id требуется одна структура")
    directory = _artifact(Path(root).resolve(), candidate["model_dir"])
    predictions = np.asarray(predict_solubility(directory, structures), dtype=np.float64)
    if predictions.shape != (len(ids),) or not np.isfinite(predictions).all():
        raise ValueError(f"Отсутствует конечный прогноз для каждой строки: {candidate['id']}")
    return predictions


def validate_tabular_candidates(root: Path, candidates: list[dict]) -> list[dict]:
    root = Path(root).resolve()
    source = ExperimentSource(root)
    train = reference_targets(source, "train")
    validation = reference_targets(source, "validation")
    folds = fold_series(source)
    structures = source.rows["validation"].loc[validation.index, "canonical_smiles"].to_list()
    audit = []
    for entry in candidates:
        directory = (root / entry["oof_path"]).parent
        oof = aligned_predictions(directory, "oof_predictions.csv", train, folds).to_numpy()
        archive = aligned_predictions(directory, "validation_predictions.csv", validation).to_numpy()
        errors = np.abs(oof - train.to_numpy())
        cv = np.mean([errors[folds.to_numpy() == fold].mean() for fold in sorted(folds.unique())])
        mae = np.abs(archive - validation.to_numpy()).mean()
        if not np.allclose([mae, cv, errors.mean()], [entry["validation_mae"], entry["cv_mae"], entry["oof_mae"]],
                           rtol=1e-7, atol=1e-8):
            raise ValueError(f"Метрики по сохранённым строкам расходятся с рейтингом: {entry['id']}")
        if entry["member_oof"]:
            member_predictions = []
            weights = []
            for member in entry["member_oof"]:
                member_dir = (root / member["oof_path"]).parent
                member_predictions.append(aligned_predictions(member_dir, "oof_predictions.csv", train, folds))
                weights.append(member["weight"])
            if not np.allclose(np.column_stack(member_predictions) @ weights, oof, rtol=1e-12, atol=1e-12):
                raise ValueError("Сохранённые OOF-прогнозы не воспроизводятся по весам ансамбля")
        predictions = predict_tabular(root, entry, validation.index.to_numpy(), structures)
        if not np.allclose(predictions, archive, rtol=1e-5, atol=2e-5):
            raise ValueError(f"Прогноз по SMILES расходится с результатом на Validation: {entry['id']}")
        audit.append({"id": entry["id"], "oof_rows": len(oof), "validation_rows": len(archive),
                      "max_prediction_difference": float(np.max(np.abs(predictions - archive)))})
    return audit
