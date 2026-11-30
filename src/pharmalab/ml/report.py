import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import DataStructs

from ..dataset import load_split
from ..features import FEATURE_NAMES
from ..schema import PROJECT_ROOT
from ..split_audit import _bit_vectors
from ..split_files import sha256_path, verified_file
from .metrics import calculate_metrics
from .model_registry import experiment_matrix
from .report_figures import comparison_figures, diagnostic_figures, draw_difficult_molecules


SCORE_FIELDS = (
    "train_mae", "cv_mae_mean", "cv_mae_std", "oof_mae", "validation_mae", "validation_rmse",
    "validation_r2", "validation_median_ae", "validation_bias", "generalization_gap",
    "search_time_seconds", "fit_time_seconds", "inference_median_ms", "inference_p95_ms", "model_size_bytes",
)
TIE_BREAK = ["validation_mae", "validation_rmse", "cv_mae_mean", "model_size_bytes", "model_name", "feature_set"]
DIAGNOSTIC = "esol_fixed_rdkit_approx"


def nearest_analogues(query_bits, train_bits, query_ids, train_ids, count=3) -> pd.DataFrame:
    queries, reference = _bit_vectors(query_bits), _bit_vectors(train_bits)
    train_ids = np.asarray(train_ids)
    if (len(train_ids) != len(reference) or len(query_ids) != len(queries)
            or not len(reference) or count < 1 or len(np.unique(train_ids)) != len(train_ids)):
        raise ValueError("Некорректное число исходных отпечатков или идентификаторов")
    rows = []
    for row_id, vector in zip(query_ids, queries, strict=True):
        similarity = np.asarray(DataStructs.BulkTanimotoSimilarity(vector, reference))
        order = np.lexsort((train_ids, -similarity))[:count]
        rows.extend((row_id, rank, train_ids[i], similarity[i]) for rank, i in enumerate(order, 1))
    return pd.DataFrame(rows, columns=["row_id", "neighbor_rank", "train_row_id", "similarity"])


def validation_context(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    processed = root / "data" / "processed"
    options = {"processed_dir": processed, "lock_path": root / "configs" / "hybrid_scaffold_ids.json"}
    train_bits, train_y, train_ids = load_split("train", "morgan", **options)
    val_bits, val_y, val_ids = load_split("validation", "morgan", **options)
    descriptors, desc_y, desc_ids = load_split("validation", "descriptors", **options)
    if (not np.array_equal(desc_ids, val_ids) or not np.array_equal(desc_y, val_y)
            or np.intersect1d(train_ids, val_ids).size):
        raise ValueError("Нарушено соответствие строк Train и Validation")
    manifest = json.loads((processed / "splits/hybrid_scaffold/manifest.json").read_bytes())
    columns = ["row_id", "canonical_smiles", "Group", "num_fragments", "has_charged_atoms"]
    with verified_file(processed / "clean_dataset.csv", manifest["dataset_sha256"]) as stream:
        molecules = pd.read_csv(stream, usecols=columns).set_index("row_id")
    with verified_file(processed / "scaffold_metadata.csv", manifest["scaffold_metadata_sha256"]) as stream:
        structure = pd.read_csv(stream, usecols=["row_id", "structural_group_id", "is_acyclic"]).set_index("row_id")
    val = molecules.loc[val_ids].join(structure.loc[val_ids], validate="one_to_one")
    val["actual_logs"] = val_y
    val["MolWt"] = descriptors[:, FEATURE_NAMES.index("MolWt")]
    val["MolLogP"] = descriptors[:, FEATURE_NAMES.index("MolLogP")]
    nearest = nearest_analogues(val_bits, train_bits, val_ids, train_ids)
    train = molecules.loc[train_ids, ["canonical_smiles"]].rename(columns={"canonical_smiles": "train_smiles"})
    train["train_logs"] = train_y
    nearest = nearest.join(train, on="train_row_id", validate="many_to_one")
    top = nearest[nearest["neighbor_rank"].eq(1)].set_index("row_id")
    val["nearest_train_similarity"] = top.loc[val_ids, "similarity"]
    return val, nearest, train["train_logs"]


def _predictions(path: Path, expected: pd.Series) -> pd.DataFrame:
    numeric = ("actual_logs", "predicted_logs", "residual", "absolute_error")
    pred = pd.read_csv(path, usecols=["row_id", *numeric],
                       converters=dict.fromkeys(numeric, float)).set_index("row_id")
    if (not pd.api.types.is_integer_dtype(pred.index.dtype) or not pred.index.is_unique or
            not pred.index.sort_values().equals(expected.index.sort_values())):
        raise ValueError(f"{path.name}: прогнозы не покрывают заданную выборку ровно один раз")
    pred = pred.loc[expected.index]
    if not np.isfinite(pred.to_numpy()).all() or not np.array_equal(pred["actual_logs"], expected):
        raise ValueError(f"{path.name}: неверные значения LogS или нечисловой прогноз")
    if not np.array_equal(pred["absolute_error"], pred["residual"].abs()):
        raise ValueError(f"{path.name}: абсолютная ошибка расходится с остатком")
    predicted = pred["predicted_logs"].to_numpy()
    if not np.array_equal(expected - predicted, pred["residual"]):
        predicted = predicted.astype(np.float32).astype(np.float64)
        if not np.array_equal(expected - predicted, pred["residual"]):
            raise ValueError(f"{path.name}: сохранённые прогнозы расходятся с остатками")
        pred["predicted_logs"] = predicted
    return pred


def rank_models(records: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(records)
    if table.duplicated(["model_name", "feature_set"]).any():
        raise ValueError("Повтор результата для одной конфигурации")
    ok = table["status"].eq("success")
    scored = table.loc[ok].sort_values(TIE_BREAK)
    dummy = scored[scored["model_name"].eq("dummy_median")]
    if len(dummy) > 1:
        raise ValueError("Медианный Dummy представлен несколькими конфигурациями")
    table = pd.concat([scored, table.loc[~ok].sort_values(["model_name", "feature_set"])], ignore_index=True)
    table["selection_eligible"] = table["status"].eq("success") & table["model_name"].ne(DIAGNOSTIC)
    baseline = float(dummy.iloc[0]["validation_mae"]) if len(dummy) else np.nan
    table["improvement_over_dummy_percent"] = (
        100 * (baseline - table["validation_mae"]) / baseline if baseline > 0 else np.nan
    )
    return table


def error_by_group(frame: pd.DataFrame) -> pd.DataFrame:
    similarity = frame["nearest_train_similarity"]
    if not similarity.between(0, 1, inclusive="both").all():
        raise ValueError("Сходство Танимото должно находиться в интервале [0, 1]")
    criteria = {
        "solubility": pd.cut(frame["actual_logs"], [-np.inf, -4, -2, 0, np.inf], right=False,
                             labels=["<−4", "[−4, −2)", "[−2, 0)", "≥0"]),
        "similarity": pd.cut(similarity, [0, .3, .5, .7, .85, np.nextafter(1., np.inf)], right=False,
                             labels=["[0, 0.30)", "[0.30, 0.50)", "[0.50, 0.70)", "[0.70, 0.85)", "[0.85, 1]"]),
        "reliability": pd.Categorical(frame["Group"], [f"G{i}" for i in range(1, 6)]),
        "ring_system": frame["is_acyclic"].map({True: "acyclic", False: "cyclic"}),
        "charged_atoms": frame["has_charged_atoms"].map({True: "charged", False: "uncharged"}),
        "components": np.where(frame["num_fragments"] > 1, "multiple", "single"),
    }
    errors = frame[["absolute_error", "residual"]].assign(squared_error=np.square(frame["residual"]))
    tables = []
    for dimension, labels in criteria.items():
        by_group = errors.groupby(labels, observed=False)
        summary = by_group.agg(count=("absolute_error", "size"), mae=("absolute_error", "mean"),
                               mse=("squared_error", "mean"), mean_residual=("residual", "mean"))
        if summary["count"].sum() != len(frame):
            raise ValueError(f"Отсутствуют значения для группировки ошибок по {dimension}")
        summary["rmse"] = np.sqrt(summary.pop("mse"))
        summary["bias"] = -summary.pop("mean_residual")
        summary["limited_sample"] = summary["count"] < 20
        tables.append(summary.rename_axis("group").reset_index().assign(dimension=dimension))
    return pd.concat(tables, ignore_index=True)


def _records(run_dir: Path, expected_pairs, val: pd.DataFrame, train_y: pd.Series, root: Path):
    records, predictions = [], {}
    signature = None
    split = root / "data/processed/splits/hybrid_scaffold"
    manifest_path = split / "manifest.json"
    provenance_hashes = {
        "dataset_sha256": json.loads(manifest_path.read_bytes())["dataset_sha256"],
        "split_manifest_sha256": sha256_path(manifest_path),
        "cv_folds_sha256": sha256_path(split / "cv_folds.csv"),
    }
    for model, features in expected_pairs:
        directory = run_dir / model / features
        metrics_path, failure_path = directory / "metrics.json", directory / "failure.json"
        if not metrics_path.exists():
            if not failure_path.is_file():
                raise ValueError(f"Конфигурация {model}/{features} ещё не имеет результата")
            failure = json.loads(failure_path.read_bytes())
            if (failure["model_name"], failure["feature_set"], failure["status"]) != (model, features, "failed"):
                raise ValueError(f"Неверный журнал ошибки {directory}")
            records.append({**dict.fromkeys(SCORE_FIELDS, np.nan), "model_name": model, "feature_set": features,
                            "feature_count": failure.get("feature_count"), "status": "failed",
                            "error": failure["error"], "artifact_path": str(directory.relative_to(root))
                            if directory.is_relative_to(root) else str(directory)})
            continue
        metadata = json.loads((directory / "metadata.json").read_bytes())
        metrics = json.loads(metrics_path.read_bytes())
        if ((metadata["model_name"], metadata["feature_set"]) != (model, features) or metrics["status"] != "success"
                or metadata["split_method"] != "hybrid_scaffold" or metadata["test_evaluated"] is not False):
            raise ValueError(f"Неверный протокол эксперимента {directory}")
        if any(metadata[k] != expected for k, expected in provenance_hashes.items()):
            raise ValueError(f"Исходные данные или фолды расходятся с артефактом {directory}")
        provenance = tuple(metadata[k] for k in ("experiment_version", "git_commit", "dataset_sha256",
                                                  "split_manifest_sha256", "cv_folds_sha256", "config_sha256",
                                                  "mode", "random_seed"))
        if signature is not None and provenance != signature:
            raise ValueError("В отчёте смешаны результаты разных версий эксперимента")
        signature = provenance
        for name in ("model.joblib", "metrics.json", "validation_predictions.csv", "oof_predictions.csv"):
            if sha256_path(directory / name) != metadata["output_sha256"][name]:
                raise ValueError(f"Контрольная сумма {directory / name} отличается от сохранённой")
        pred = _predictions(directory / "validation_predictions.csv", val["actual_logs"])
        oof = _predictions(directory / "oof_predictions.csv", train_y)
        fitted = directory / "model.joblib"
        if fitted.stat().st_size != metrics["model_size_bytes"]:
            raise ValueError(f"Размер сохранённой модели расходится с метриками {directory}")
        if (not np.isfinite([metrics[k] for k in SCORE_FIELDS]).all()
                or not np.isclose(metrics["oof_mae"], oof["absolute_error"].mean(), rtol=1e-10, atol=1e-12)):
            raise ValueError(f"Некорректные показатели качества {directory}")
        validation_scores = calculate_metrics(pred["actual_logs"].to_numpy(), pred["predicted_logs"].to_numpy())
        mapping = {"mae": "validation_mae", "rmse": "validation_rmse", "r2": "validation_r2",
                   "median_absolute_error": "validation_median_ae", "mean_bias": "validation_bias"}
        if not all(np.isclose(metrics[name], validation_scores[key], rtol=1e-10, atol=1e-12)
                   for key, name in mapping.items()):
            raise ValueError(f"Validation predictions расходятся с метриками {directory}")
        records.append({"model_name": model, "feature_set": features, "feature_count": metadata["feature_count"],
                        "status": "success", **{k: metrics[k] for k in SCORE_FIELDS},
                        "artifact_path": str(fitted.relative_to(root)) if fitted.is_relative_to(root) else str(fitted)})
        predictions[(model, features)] = pred
    return records, predictions


def _conclusions(table: pd.DataFrame, groups: pd.DataFrame, worst: pd.DataFrame, analogues: pd.DataFrame,
                 n_train: int, n_val: int) -> str:
    ranked = table[table["selection_eligible"]]
    winner = ranked.iloc[0]
    group_stats = groups[(groups["model_name"] == winner.model_name) &
                         (groups["feature_set"] == winner.feature_set)]
    lines = [
        "# Прогноз водной растворимости на новых каркасах", "",
        f"На Validation минимальная MAE у `{winner.model_name}` на признаках `{winner.feature_set}` "
        f"({winner.validation_mae:.3f} LogS). RMSE составляет {winner.validation_rmse:.3f} LogS, "
        f"R² — {winner.validation_r2:.3f}. Среднее смещение прогноза — {winner.validation_bias:+.3f} LogS.",
        "", f"В Train вошло {n_train} молекул, в Validation — {n_val}. Параметры выбирались по средней MAE "
        "трёх фолдов внутри Train с изоляцией структурных групп. Каждый OOF-прогноз получен на отложенной "
        "части своего фолда после выбора параметров. Сравнение кандидатов выполнено на одной Validation. "
        "Test зарезервирован для общей финальной оценки.",
        "", "## Сравнение кандидатов", "",
        "| Алгоритм | Признаки | MAE Validation | RMSE Validation | MAE CV | MAE OOF |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in ranked.drop_duplicates("model_name").itertuples(index=False):
        lines.append(f"| {row.model_name} | {row.feature_set} | {row.validation_mae:.3f} | {row.validation_rmse:.3f} "
                     f"| {row.cv_mae_mean:.3f} | {row.oof_mae:.3f} |")
    baseline = ranked.loc[ranked["model_name"].eq("dummy_median")]
    if not baseline.empty:
        lines += ["", f"MAE медианного Dummy составляет {baseline.iloc[0].validation_mae:.3f} LogS."]
        if np.isfinite(winner.improvement_over_dummy_percent):
            lines.append(f"Относительное снижение MAE у лучшего кандидата — {winner.improvement_over_dummy_percent:.2f}%.")
    else:
        lines += ["", "Расчёт медианного Dummy завершился ошибкой. Сравнение с ним отсутствует."]
    lines += [f"Разница между MAE на Validation и MAE на Train составляет {winner.generalization_gap:+.3f} LogS.",
              "", "## Представление молекулы", ""]
    common = ranked[ranked["feature_set"].isin(("descriptors", "morgan", "combined"))]
    for features, part in common.groupby("feature_set", sort=False):
        best = part.iloc[0]
        lines.append(f"- `{features}` — минимальная MAE {best.validation_mae:.3f} LogS у `{best.model_name}`.")
    diag = table.loc[table["model_name"].eq(DIAGNOSTIC) & table["status"].eq("success")]
    if len(diag):
        lines.extend(["", f"Для ESOL Fixed с дескрипторами RDKit получена MAE {diag.iloc[0].validation_mae:.3f} LogS. "
                      "Коэффициенты взяты из опубликованной модели. Возможное пересечение её обучающих данных "
                      "с AqSolDB оставляет этот результат внешним диагностическим ориентиром."])
    lines += ["", "## Ошибки лучшей модели", ""]
    for dimension, title in (("solubility", "LogS"), ("similarity", "Сходство с Train"),
                             ("reliability", "Группа AqSolDB"), ("ring_system", "Циклы"),
                             ("charged_atoms", "Заряженные атомы"), ("components", "Компоненты")):
        subset = group_stats[(group_stats["dimension"] == dimension) & ~group_stats["limited_sample"]]
        if subset.empty:
            lines.append(f"- {title} — все группы содержат менее 20 молекул.")
            continue
        peak = subset.nlargest(1, "mae").iloc[0]
        lines.append(f"- {title} — наибольшая MAE среди групп с n ≥ 20 равна {peak.mae:.3f} LogS "
                     f"в группе `{peak.group}` (n = {peak['count']}, смещение {peak.bias:+.3f} LogS).")
    example = worst[worst["model_name"].eq(winner.model_name)].iloc[0]
    analogue = analogues[(analogues["row_id"] == example.row_id) & (analogues["neighbor_rank"] == 1)].iloc[0]
    lines += ["", f"Наибольшая абсолютная ошибка у молекулы Validation с row_id {example.row_id}. "
              f"Измеренный LogS равен {example.actual_logs:.3f}, прогноз — {example.predicted_logs:.3f}. "
              f"Ближайший по Morgan аналог в Train имеет row_id {analogue.train_row_id} и LogS "
              f"{analogue.train_logs:.3f}. Сходство Танимото для этой пары — {analogue.similarity:.3f}.",
              "", "В таблице подгрупп флаг `limited_sample` отмечает оценки менее чем по 20 молекулам. "
              "Смещение определено как прогноз минус наблюдение. Для графиков остатков используется "
              "измерение минус прогноз.",
              "", "Для 20 наибольших ошибок каждого алгоритма сохранены структуры и три ближайших аналога "
              "из Train с экспериментальными LogS. Различия между близкими аналогами могут отражать "
              "влияние химической формы или условий измерения. Проверка этой гипотезы требует сведений "
              "о pH, температуре и методике конкретного опыта.",
              "", "Выбор лучшей конфигурации по Validation вносит оптимизм в её оценку. "
              "Переносимость на другие лабораторные источники требует независимых измерений."]
    failed = table[table["status"].ne("success")]
    if not failed.empty:
        lines.extend(["", f"Для {len(failed)} конфигураций зарегистрирована ошибка обучения. "
                      "Причины приведены в leaderboard.csv."])
    return "\n".join(lines) + "\n"


def _write_tables_and_figures(directory: Path, table: pd.DataFrame, predictions: dict, val: pd.DataFrame,
                              nearest: pd.DataFrame, n_train: int) -> None:
    scores = table.loc[table["status"].eq("success")]
    best = scores.drop_duplicates("model_name")
    table.to_csv(directory / "leaderboard.csv", index=False)
    if not table["selection_eligible"].any():
        (directory / "conclusions.md").write_text(
            "# Результаты эксперимента\n\nНи одна допустимая конфигурация не завершила обучение. "
            "Статусы конфигураций приведены в leaderboard.csv.\n", encoding="utf-8"
        )
        return
    figures = directory / "figures"
    figures.mkdir()
    comparison_figures(figures, scores)
    all_errors, group_tables, difficult = [], [], []
    for cfg in best.itertuples(index=False):
        keys = {"model_name": cfg.model_name, "feature_set": cfg.feature_set}
        pred = predictions[cfg.model_name, cfg.feature_set]
        frame = val.join(pred.drop(columns="actual_logs"), validate="one_to_one")
        model_dir = figures / cfg.model_name
        diagnostic_figures(model_dir, frame, f"{cfg.model_name} · {cfg.feature_set} · Validation")
        all_errors.append(frame.reset_index().assign(**keys))
        group_tables.append(error_by_group(frame).assign(**keys))
        if cfg.selection_eligible:
            worst = (frame.reset_index().sort_values(["absolute_error", "row_id"], ascending=[False, True])
                     .head(20).assign(**keys))
            worst["error_rank"] = np.arange(1, len(worst) + 1)
            draw_difficult_molecules(model_dir / "largest_errors.png", worst)
            difficult.append(worst)
    validation_errors = pd.concat(all_errors, ignore_index=True)
    validation_errors.to_csv(directory / "validation_errors.csv", index=False)
    groups = pd.concat(group_tables, ignore_index=True)
    groups.to_csv(directory / "error_by_group.csv", index=False)
    worst = pd.concat(difficult, ignore_index=True)
    worst.to_csv(directory / "largest_errors.csv", index=False)
    analogues = worst[["model_name", "feature_set", "error_rank", "row_id"]].merge(
        nearest, how="left", on="row_id", validate="many_to_many"
    ).sort_values(["model_name", "feature_set", "error_rank", "neighbor_rank"])
    analogues.to_csv(directory / "nearest_train_analogues.csv", index=False)
    (directory / "conclusions.md").write_text(
        _conclusions(table, groups, worst, analogues, n_train, len(val)), encoding="utf-8"
    )


def write_classical_report(run_dir: Path, output_dir: Path, *, root: Path = PROJECT_ROOT) -> pd.DataFrame:
    run_dir, output_dir, root = Path(run_dir), Path(output_dir), Path(root)
    val, nearest, train_y = validation_context(root)
    records, predictions = _records(run_dir, experiment_matrix(), val, train_y, root)
    table = rank_models(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        draft = Path(temp) / "new"
        backup = Path(temp) / "old"
        draft.mkdir()
        backup.mkdir()
        _write_tables_and_figures(draft, table, predictions, val, nearest, len(train_y))
        published = []
        try:
            for name in ("figures", "validation_errors.csv", "error_by_group.csv", "largest_errors.csv",
                         "nearest_train_analogues.csv", "conclusions.md", "leaderboard.csv"):
                destination = output_dir / name
                if destination.exists():
                    destination.replace(backup / name)
                if (draft / name).exists():
                    (draft / name).replace(destination)
                    published.append(name)
        except OSError:
            for name in reversed(published):
                (output_dir / name).replace(draft / name)
            for previous in backup.iterdir():
                previous.replace(output_dir / previous.name)
            raise
    return table
