import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dl.source import ExperimentSource
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path, verified_file


FAMILIES = {
    "linear": ("ridge", "lasso", "elastic_net"),
    "distance_kernel": ("knn", "tanimoto_knn", "svr"),
    "tree": ("random_forest", "extra_trees", "gradient_boosting", "xgboost", "catboost", "lightgbm"),
    "mlp": ("mlp_small", "mlp_medium", "mlp_large"),
}
FAMILY_BY_MODEL = {m: family for family, models in FAMILIES.items() for m in models}


def load_previous_results(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    source = ExperimentSource(root)
    _, target, ids = source.training_arrays("descriptors")
    folds = np.empty(len(ids), dtype=np.int8)
    for i, (_, held) in enumerate(source.folds):
        folds[held] = i
    records = []
    for origin, report in (("stage10", "classical"), ("stage11", "mlp")):
        board = pd.read_csv(root / "reports" / report / "leaderboard.csv")
        for row in board.to_dict("records"):
            name = row["model_name"]
            row.update(origin=origin, model_family=FAMILY_BY_MODEL.get(name, "baseline"),
                       model_id=f"{origin}:{name}:{row['feature_set']}")
            records.append(row)
            if row["status"] != "success":
                continue
            model = root / row["artifact_path"]
            meta = json.loads(model.with_name("metadata.json").read_bytes())
            if (meta["test_evaluated"] is not False or
                    any(meta.get(key) != value for key, value in source.provenance.items()) or
                    meta["feature_set"] != row["feature_set"] or sha256_path(model) != meta["model_sha256"]):
                raise ValueError(f"Исходная модель или протокол изменились: {name}, {row['feature_set']}")
            with verified_file(model.with_name("oof_predictions.csv"), meta["output_sha256"]["oof_predictions.csv"]) as f:
                oof = pd.read_csv(f, converters={"actual_logs": float, "predicted_logs": float}).sort_values("row_id")
            if (not np.array_equal(oof.row_id, ids) or not np.array_equal(oof.cv_fold, folds)
                    or not np.array_equal(oof.actual_logs, target) or not np.isfinite(oof.predicted_logs).all()):
                raise ValueError(f"Нарушен состав OOF: {model}")
            errors = oof.predicted_logs.to_numpy() - target
            mae = np.mean([np.abs(errors[folds == k]).mean() for k in range(3)])
            if not np.isclose(mae, row["cv_mae_mean"], atol=1e-8, rtol=1e-7):
                raise ValueError(f"CV MAE расходится с прогнозами: {model}")
            with verified_file(model.with_name("metrics.json"), meta["output_sha256"]["metrics.json"]) as f:
                metrics = json.load(f)
            row.update(cv_rmse_mean=np.mean([np.sqrt(np.mean(errors[folds == k] ** 2)) for k in range(3)]),
                       smiles_inference_p95_ms=metrics["smiles_inference_p95_ms"], model_sha256=meta["model_sha256"],
                       **source.provenance)
    result = pd.DataFrame(records)
    if result.model_id.duplicated().any():
        raise ValueError("В рейтинге повторяется модель с одним набором признаков")
    return result


def select_candidates(leaderboard: pd.DataFrame, max_candidates: int = 4) -> pd.DataFrame:
    if type(max_candidates) is not int or not 1 <= max_candidates <= len(FAMILIES):
        raise ValueError("Число семейств должно быть от 1 до 4")
    eligible = leaderboard[leaderboard.status.eq("success")].copy()
    eligible["model_family"] = eligible.model_name.map(FAMILY_BY_MODEL)
    eligible = eligible.loc[eligible.model_family.notna()]
    if not np.isfinite(eligible[["cv_mae_mean", "cv_rmse_mean"]]).all(axis=None):
        raise ValueError("Для выбора нужны конечные метрики перекрёстной проверки")
    for k in ("dataset_sha256", "cv_folds_sha256"):
        if eligible[k].isna().any() or eligible[k].nunique() != 1:
            raise ValueError(f"Кандидаты не имеют общего {k}")
    best = eligible.sort_values(["cv_mae_mean", "cv_rmse_mean", "model_name", "feature_set"]).drop_duplicates("model_family")
    if len(best) < max_candidates:
        raise ValueError("Для одного или нескольких семейств нет успешной конфигурации")
    cols = ["model_name", "model_family", "feature_set", "cv_mae_mean", "cv_rmse_mean", "artifact_path",
            "dataset_sha256", "cv_folds_sha256", "model_sha256"]
    return best.head(max_candidates).loc[:, cols].reset_index(drop=True)
