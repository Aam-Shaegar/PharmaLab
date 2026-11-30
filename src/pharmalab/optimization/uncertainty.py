import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ..dataset import load_split
from ..dl.source import ExperimentSource
from ..ml.artifacts import write_json
from ..ml.evaluator import calculate_residuals
from ..ml.report import nearest_analogues
from .applicability import SIMILARITY_LABELS, SIMILARITY_THRESHOLDS, fold_neighbors, similarity_bins
from .prediction_data import aligned_predictions, ensemble_candidates, fold_series, optimized_candidates, publish_directory


def fit_residual_intervals(y_true, oof_predictions, similarities, group_ids, coverage=.9, *,
                           min_bin_samples=50, min_bin_groups=10):
    residuals = np.abs(calculate_residuals(y_true, oof_predictions))
    bins = similarity_bins(similarities)
    groups = np.asarray(group_ids)
    if (bins.shape != residuals.shape or groups.shape != residuals.shape or pd.isna(groups).any()
            or not 0 < coverage < 1 or min_bin_samples < 1 or min_bin_groups < 1):
        raise ValueError("Некорректные параметры калибровки интервалов")
    global_q = float(np.quantile(residuals, coverage))
    results = []
    for i, label in enumerate(SIMILARITY_LABELS):
        select = bins == i
        size = int(select.sum())
        n_groups = len(np.unique(groups[select]))
        fallback = size < min_bin_samples or n_groups < min_bin_groups
        quantile = global_q if fallback else float(np.quantile(residuals[select], coverage))
        results.append({"category": label, "count": size, "n_groups": n_groups, "fallback": fallback, "quantile": quantile})
    return {"coverage": coverage, "global_quantile": global_q, "bins": results, "thresholds": list(SIMILARITY_THRESHOLDS),
            "quantile_method": "linear", "min_bin_samples": min_bin_samples, "min_bin_groups": min_bin_groups}


def predict_interval(prediction, similarity, calibration):
    if not np.isfinite(prediction):
        raise ValueError("Прогноз LogS должен быть конечным")
    radius = calibration["bins"][similarity_bins(similarity)]["quantile"]
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Радиус интервала должен быть конечным и неотрицательным")
    return float(prediction - radius), float(prediction + radius)


def evaluate_interval_coverage(y_true, lower, upper):
    y, lo, hi = (np.asarray(x, dtype=np.float64) for x in (y_true, lower, upper))
    if (y.ndim != 1 or not len(y) or lo.shape != y.shape or hi.shape != y.shape
            or not all(np.isfinite(x).all() for x in (y, lo, hi)) or (lo > hi).any()):
        raise ValueError("Нужны согласованные конечные границы интервалов и значения LogS")
    return {"count": len(y), "coverage_probability": float(((lo <= y) & (y <= hi)).mean()),
            "mean_prediction_interval_width": float((hi - lo).mean())}


def neighborhood_tables(source, k):
    train, y, ids = source.training_arrays("morgan")
    validation, val_y, val_ids = load_split("validation", "morgan", processed_dir=source.processed,
                                             lock_path=source.lock_path)
    train_rows = source.rows["train"]
    if not np.array_equal(val_ids, source.rows["validation"].index):
        raise ValueError("Назначения Validation расходятся с матрицей отпечатков")
    numbers = fold_series(source)
    oof = fold_neighbors(train, ids, numbers.to_numpy(), k)
    validation_neighbors = nearest_analogues(validation, train, val_ids, ids, count=k)
    details = pd.DataFrame({"smiles": train_rows.canonical_smiles, "experimental_logs": y}, index=train_rows.index)
    tables = [t.join(details, on="train_row_id", validate="many_to_one") for t in (oof, validation_neighbors)]
    return tables, pd.Series(y, index=train_rows.index), pd.Series(val_y, index=source.rows["validation"].index)


def run_uncertainty(config, artifacts, reports):
    with publish_directory(reports / "uncertainty") as output:
        return _write_intervals(config, artifacts, reports, output)


def _write_intervals(config, artifacts, reports, output):
    params = config["uncertainty"]
    source = ExperimentSource()
    candidates = optimized_candidates(artifacts, reports) + ensemble_candidates(artifacts)
    (neighbors, validation_neighbors), actual, val_y = neighborhood_tables(source, params["nearest_neighbors"])
    fold = fold_series(source)
    sim = neighbors.groupby("row_id").similarity.max().loc[actual.index]
    val_sim = validation_neighbors.groupby("row_id").similarity.max().loc[val_y.index]
    bins = similarity_bins(val_sim)
    groups = source.rows["train"].loc[actual.index, "structural_group_id"]
    neighbors.to_csv(output / "oof_neighbors.csv", index=False)
    validation_neighbors.to_csv(output / "validation_neighbors.csv", index=False)
    cal, metrics, by_bin, intervals = {}, {}, [], []
    for m in candidates:
        oof = aligned_predictions(m.directory, "oof_predictions.csv", actual, fold)
        pred = aligned_predictions(m.directory, "validation_predictions.csv", val_y)
        c = fit_residual_intervals(actual, oof, sim, groups, params["target_coverage"],
                                   min_bin_samples=params["min_bin_samples"], min_bin_groups=params["min_bin_groups"])
        cal[m.model_id] = c
        metrics[m.model_id] = {}
        for method in ("global", "similarity"):
            q = c["global_quantile"] if method == "global" else np.array([r["quantile"] for r in c["bins"]])[bins]
            lo, hi = pred.to_numpy() - q, pred.to_numpy() + q
            frame = pd.DataFrame({"row_id": val_y.index, "model_id": m.model_id, "method": method,
                                  "max_similarity": val_sim.to_numpy(), "actual_logs": val_y.to_numpy(),
                                  "predicted_logs": pred.to_numpy(), "lower": lo, "upper": hi})
            if m.family == "ensemble":
                data = pd.read_csv(m.directory / "validation_predictions.csv", usecols=["row_id", "ensemble_disagreement"])
                frame = frame.merge(data, on="row_id", validate="one_to_one")
            intervals.append(frame)
            metrics[m.model_id][method] = evaluate_interval_coverage(val_y, lo, hi)
            for i, label in enumerate(SIMILARITY_LABELS):
                mask = bins == i
                subset = (evaluate_interval_coverage(val_y[mask], lo[mask], hi[mask]) if mask.any()
                          else {"count": 0, "coverage_probability": None, "mean_prediction_interval_width": None})
                by_bin.append({"model_id": m.model_id, "method": method, "category": label,
                               "calibration_fallback": method == "similarity" and c["bins"][i]["fallback"], **subset})
    write_json(output / "calibration.json", {"models": cal, "source": "train_oof", **source.provenance})
    write_json(output / "coverage_metrics.json", {"models": metrics, "partition": "validation", "test_evaluated": False})
    table = pd.DataFrame(by_bin)
    table.to_csv(output / "coverage_by_similarity.csv", index=False)
    full = pd.concat(intervals, ignore_index=True)
    full.to_csv(output / "validation_intervals.csv", index=False)
    figure = Figure(figsize=(10, 5.2), dpi=150, layout="constrained")
    ax = figure.subplots()
    for model_id, data in full[full.method.eq("similarity")].groupby("model_id"):
        widths = np.sort((data.upper - data.lower).to_numpy())
        ax.step(widths, np.arange(1, len(widths) + 1) / len(widths), where="post", label=model_id.split(":")[1])
    ax.set(xlabel="Ширина интервала, LogS", ylabel="Доля молекул Validation", title="Распределение ширины эмпирических интервалов")
    ax.legend(fontsize=8)
    figure.savefig(output / "interval_width_distribution.png")
    figure = Figure(figsize=(10, 5.2), dpi=150, layout="constrained")
    ax = figure.subplots()
    for model_id, data in table[table.method.eq("similarity")].groupby("model_id"):
        ax.plot(range(len(data)), data.coverage_probability, marker="o", label=model_id.split(":")[1])
    ax.axhline(params["target_coverage"], color="0.35", ls="--", lw=1)
    ax.set_xticks(range(5), ["<0.30", "0.30–0.50", "0.50–0.70", "0.70–0.85", "≥0.85"])
    ax.set(xlabel="Максимальное сходство Танимото с Train", ylabel="Покрытие на Validation", ylim=(0,1.02))
    ax.legend(fontsize=8)
    figure.savefig(output / "coverage_vs_similarity.png")
    lines = ["# Эмпирические интервалы LogS", "",
             f"Радиус вычислен по {len(actual)} абсолютным ошибкам OOF. Для каждой из молекул Train ближайшие "
             "аналоги найдены среди обучающих молекул её фолда. Для Validation индекс содержит весь Train.", "",
             "| Модель | Покрытие, глобальное | Средняя ширина, LogS | Покрытие, по сходству | Средняя ширина, LogS |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for model_id, values in metrics.items():
        g, b = values["global"], values["similarity"]
        lines.append(f"| {model_id} | {g['coverage_probability']:.1%} | {g['mean_prediction_interval_width']:.3f} | "
                     f"{b['coverage_probability']:.1%} | {b['mean_prediction_interval_width']:.3f} |")
    first = next(iter(cal.values()))["bins"]
    fallback = [r["category"] for r in first if r["fallback"]]
    lines.extend(["", f"Целевое эмпирическое покрытие — {params['target_coverage']:.0%}. "
                  f"Число диапазонов с глобальным квантилем из-за нехватки данных — {len(fallback)} из пяти."
                  + (" Такие диапазоны включают " + ", ".join(fallback) + "." if fallback else ""),
                  "Для ансамблей дополнительно сохранено стандартное отклонение прогнозов участников с делением на "
                  "число моделей. Оно измеряет согласие прогнозов. Покрытие измерено на доступной Validation и может "
                  "измениться при другом распределении структур.", ""])
    (output / "conclusions.md").write_text("\n".join(lines))
    return metrics
