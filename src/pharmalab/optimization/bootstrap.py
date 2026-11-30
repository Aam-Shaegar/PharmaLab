import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ..dl.source import ExperimentSource
from ..ml.evaluator import calculate_residuals
from ..schema import PROJECT_ROOT
from .prediction_data import (aligned_predictions, ensemble_candidates, optimized_candidates, previous_candidates,
                              publish_directory, read_json, reference_targets)


def _group_errors(errors, groups, n_resamples, seed, confidence_level):
    groups = np.asarray(groups)
    if (groups.shape != errors.shape or pd.isna(groups).any() or type(n_resamples) is not int
            or n_resamples < 1 or not 0 < confidence_level < 1):
        raise ValueError("Недопустимые группы или настройки бутстрэпа")
    inverse = np.unique(groups, return_inverse=True)[1]
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=errors)
    generator = np.random.default_rng(seed)
    estimates = np.empty(n_resamples)
    for start in range(0, n_resamples, 128):
        sample = generator.integers(len(counts), size=(min(128, n_resamples - start), len(counts)))
        estimates[start:start + len(sample)] = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    alpha = (1 - confidence_level) / 2
    low, high = np.quantile(estimates, [alpha, 1 - alpha])
    return {"ci_lower": float(low), "ci_upper": float(high), "n_groups": len(counts), "n_resamples": n_resamples,
            "confidence_level": confidence_level, "seed": seed}, (sums / counts).mean()


def bootstrap_metric(y_true, y_pred, group_ids, n_resamples=2000, seed=42, *, confidence_level=.95):
    errors = np.abs(calculate_residuals(y_true, y_pred))
    result, macro = _group_errors(errors, group_ids, n_resamples, seed, confidence_level)
    return {**result, "mae": float(errors.mean()), "group_macro_mae": float(macro)}


def paired_bootstrap_comparison(y_true, predictions_a, predictions_b, group_ids, n_resamples=2000, seed=42,
                                *, confidence_level=.95):
    a = np.abs(calculate_residuals(y_true, predictions_a))
    b = np.abs(calculate_residuals(y_true, predictions_b))
    difference = a - b
    result, _ = _group_errors(difference, group_ids, n_resamples, seed, confidence_level)
    return {**result, "mae_a": float(a.mean()), "mae_b": float(b.mean()), "delta_mae": float(difference.mean())}


def run_bootstrap(config, artifacts, reports):
    with publish_directory(reports / "statistics") as output:
        return _write_bootstrap(config, artifacts, reports, output)


def _write_bootstrap(config, artifacts, reports, output):
    source = ExperimentSource()
    actual = reference_targets(source, "validation")
    groups = source.rows["validation"].loc[actual.index, "structural_group_id"]
    initial = previous_candidates(PROJECT_ROOT)
    optimized = optimized_candidates(artifacts, reports)
    ensembles = ensemble_candidates(artifacts)
    pool = initial + optimized + ensembles
    params = {k: config["bootstrap"][k] for k in ("n_resamples", "seed", "confidence_level")}
    rows, predictions = [], {}
    for model in pool:
        pred = aligned_predictions(model.directory, "validation_predictions.csv", actual)
        predictions[model.model_id] = pred
        stats = bootstrap_metric(actual, pred, groups, **params)
        rows.append({"model_id": model.model_id, "model_name": model.model_name, "feature_set": model.feature_set,
                     "origin": model.origin, **stats})
    rows = pd.DataFrame(rows).sort_values(["mae", "model_id"])
    records = []
    def compare(label, key_a, key_b):
        records.append({"comparison": label, "model_a": key_a, "model_b": key_b,
                        **paired_bootstrap_comparison(actual, predictions[key_a], predictions[key_b], groups, **params)})
    for model in optimized:
        old = next(m for m in initial if (m.model_name, m.feature_set) == (model.model_name, model.feature_set))
        key = model.model_id
        if read_json(model.directory / "best_params.json")["source"] == "previous":
            key += ":trial_best"
            predictions[key] = aligned_predictions(model.directory / "trial_best", "validation_predictions.csv", actual)
        compare("hpo_vs_original", key, old.model_id)
    single = [m for m in initial + optimized if m.model_name != "esol_fixed_rdkit_approx"]
    def lowest(models):
        ids = {m.model_id for m in models}
        return rows.loc[rows.model_id.isin(ids), "model_id"].iloc[0]
    compare("mlp_vs_tree", lowest([m for m in single if m.model_name.startswith("mlp_")]),
            lowest([m for m in single if m.model_name in ("extra_trees", "random_forest", "catboost", "xgboost",
                                                          "lightgbm", "gradient_boosting")]))
    compare("ensemble_vs_single", lowest(ensembles), lowest(single))
    pairs = pd.DataFrame(records)
    rows.to_csv(output / "bootstrap_intervals.csv", index=False)
    pairs.to_csv(output / "paired_comparisons.csv", index=False)
    fig = Figure(figsize=(9, 4.8), dpi=150, layout="constrained")
    ax = fig.subplots()
    for i, row in enumerate(pairs.itertuples()):
        ax.plot([row.ci_lower, row.ci_upper], [i, i], color="#28737d", linewidth=2)
        ax.plot(row.delta_mae, i, "o", color="#16394b")
    labels = []
    for row in pairs.itertuples():
        left, right = row.model_a.split(":")[1], row.model_b.split(":")[1]
        labels.append(f"{left} (подбор − исходная)" if row.comparison == "hpo_vs_original" else f"{left} − {right}")
    ax.set_yticks(range(len(pairs)), labels)
    ax.axvline(0, color="0.3", linestyle="--", linewidth=1)
    ax.set_xlabel("Разность MAE на Validation, LogS")
    ax.set_title("Парные интервалы по структурным группам")
    fig.savefig(output / "confidence_intervals.png")
    lines = ["# Сравнение ошибок на Validation", "",
             f"Сравнивались {len(actual)} молекул из {groups.nunique()} структурных групп. "
             f"Для каждой пары произведено {params['n_resamples']} общих выборок групп с возвращением. "
             "Отрицательная разность означает меньшую MAE первой модели.", "",
             "| Первая модель | Вторая модель | Разность MAE | 95% интервал |", "| --- | --- | ---: | --- |"]
    for row in pairs.itertuples():
        lines.append(f"| {row.model_a} | {row.model_b} | {row.delta_mae:+.4f} | [{row.ci_lower:+.4f}, {row.ci_upper:+.4f}] |")
    lines.extend(["", "Интервал, включающий ноль, допускает оба направления различия. Бутстрэп оценивает "
                  "вариативность на имеющихся структурных группах. Эта Validation ранее использовалась "
                  "для сравнения кандидатов. Переносимость на новое химическое пространство требует отдельной оценки.", ""])
    (output / "conclusions.md").write_text("\n".join(lines))
    return rows
