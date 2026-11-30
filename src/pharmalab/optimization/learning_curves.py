from pathlib import Path

import numpy as np
import pandas as pd

from ..dl.source import ExperimentSource
from ..eda.figures import figure
from .feature_selection import FEATURES
from .prediction_data import publish_directory
from .research import evaluate_fit, finalists, validation_arrays, with_runtime


def nested_group_subsets(groups, train_indices, fractions, seed=42):
    groups = np.asarray(groups)
    ix = np.asarray(train_indices)
    fractions = np.asarray(fractions, dtype=float)
    if (ix.ndim != 1 or ix.dtype.kind not in "iu" or not len(ix) or np.unique(ix).size != len(ix)
            or ix.min() < 0 or ix.max() >= len(groups) or groups.ndim != 1 or pd.isna(groups[ix]).any()):
        raise ValueError("Ожидаются уникальные позиции Train с заданными структурными группами")
    if (fractions.ndim != 1 or not len(fractions) or not np.isfinite(fractions).all() or fractions[0] <= 0
            or fractions[-1] > 1 or (np.diff(fractions) <= 0).any()):
        raise ValueError("Доли обучающей выборки должны возрастать в интервале (0, 1]")
    labels, group_indices, counts = np.unique(groups[ix], return_inverse=True, return_counts=True)
    if len(labels) < len(fractions):
        raise ValueError("Для каждой точки кривой требуется отдельная структурная группа")
    order = np.random.default_rng(seed).permutation(len(labels))
    cumulative = np.cumsum(counts[order])
    subsets = []
    count = 0
    for step, fraction in enumerate(fractions):
        target = int(np.ceil(fraction * len(ix)))
        target_count = np.searchsorted(cumulative, target) + 1
        remaining_steps = len(fractions) - step - 1
        count = min(max(count + 1, target_count), len(labels) - remaining_steps)
        subsets.append(np.sort(ix[np.isin(group_indices, order[:count])]))
    return subsets


def _learning_candidate(candidate, config):
    source = ExperimentSource()
    feature_set = candidate["feature_set"]
    X, y, ids = source.training_arrays(feature_set)
    groups = source.rows["train"].structural_group_id.to_numpy()
    options = config["learning_curves"]
    rows = []
    for fold, (train, hold) in enumerate(source.folds):
        subsets = nested_group_subsets(groups, train, options["train_fractions"], options["seed"])
        for fraction, ix in zip(options["train_fractions"], subsets, strict=True):
            metrics = evaluate_fit(candidate, feature_set, FEATURES[feature_set], (X[ix], y[ix], ids[ix]),
                                   (X[hold], y[hold], ids[hold]), options["seed"])
            rows.append({"model_name": candidate["model_name"], "feature_set": feature_set, "fold": fold,
                         "seed": options["seed"], "target_fraction": fraction, "actual_fraction": len(ix) / len(train),
                         "train_count": len(ix), "train_groups": np.unique(groups[ix]).size, "holdout_count": len(hold),
                         **metrics})
    return rows


def run_learning_curves(config, artifacts, reports):
    with publish_directory(Path(reports) / "learning_curves") as draft:
        return _write_curves(config, artifacts, reports, draft)


def _write_curves(config, artifacts, reports, directory):
    candidates = finalists(artifacts, reports, families=True)
    rows = []
    for candidate in candidates:
        rows.extend(with_runtime(candidate, _learning_candidate, config))
    results = pd.DataFrame(rows)
    _write_curve_report(results, directory)
    return results


def _write_curve_report(results, directory):
    results.to_csv(directory / "results.csv", index=False)
    lines = ["# Влияние размера обучающей выборки", "",
             "На каждой из пяти точек в обучающую подвыборку добавляется хотя бы одна структурная группа. "
             "На последних шагах сохраняется резерв групп. Фактические доли указаны в таблице. В пределах фолда контрольные строки одинаковы.", ""]
    for name, frame in results.groupby("model_name"):
        kind = "mlp" if name.startswith("mlp_") else "tree"
        stats = frame.groupby("target_fraction")[["actual_fraction", "train_mae", "mae"]].mean()
        deviations = frame.groupby("target_fraction").mae.std()
        with figure(directory / f"{kind}_learning_curve.png", name, "Доля обучающей части фолда, %",
                    "Средняя MAE, LogS") as ax:
            percentages = stats.actual_fraction * 100
            ax.plot(percentages, stats.train_mae, "o-", label="Обучающая часть")
            ax.errorbar(percentages, stats.mae, yerr=deviations, fmt="o-", capsize=3,
                        label="Контрольная часть, ±1 SD по фолдам")
            ax.legend()
            ax.grid(alpha=.2)
        start, end = stats.iloc[0], stats.iloc[-1]
        lines.append(f"Для {name} при переходе с {start.actual_fraction:.1%} до {end.actual_fraction:.1%} "
                     f"контрольная MAE изменилась с {start.mae:.4f} до {end.mae:.4f} LogS. "
                     f"На полном объёме разница между контрольной и обучающей ошибкой составила "
                     f"{end.mae - end.train_mae:+.4f} LogS.\n")
    (directory / "conclusions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _robust_candidate(candidate, config):
    import json

    seeds = config["robustness_seeds"]
    name, feature = candidate["model_name"], candidate["feature_set"]
    original_seed = config["search"]["seed"]
    source = ExperimentSource()
    train = source.training_arrays(feature)
    validation = validation_arrays(source, feature)
    ref = json.loads((candidate["folder"] / "metrics.json").read_bytes())
    deterministic = name in {"ridge", "svr", "knn", "tanimoto_knn"} or (
        name in {"lasso", "elastic_net"} and candidate["params"].get("selection", "cyclic") == "cyclic")
    if name == "ridge" and candidate["params"].get("solver", "auto") in {"sag", "saga"}:
        deterministic = False
    results = []
    for seed in seeds:
        if seed == original_seed or deterministic:
            metrics = {k: ref["validation_" + k] for k in ("mae", "rmse", "r2")}
            elapsed = ref["fit_time_seconds"] if seed == original_seed else 0.
            method = "principal_fit" if seed == original_seed else "deterministic_result"
        else:
            metrics = evaluate_fit(candidate, feature, FEATURES[feature], train, validation, seed)
            elapsed = metrics["training_time"]
            method = "refit"
        results.append({"model_name": name, "feature_set": feature, "seed": seed, "method": method,
                        **{"validation_" + k: metrics[k] for k in ("mae", "rmse", "r2")}, "training_time": elapsed})
    return results


def run_robustness(config, artifacts, reports):
    result = []
    for candidate in finalists(artifacts, reports):
        result.extend(with_runtime(candidate, _robust_candidate, config))
    table = pd.DataFrame(result)
    table["seed_mae_std"] = table.groupby("model_name").validation_mae.transform("std")
    table["seed_mae_mean"] = table.groupby("model_name").validation_mae.transform("mean")
    table.to_csv(Path(reports) / "seed_robustness.csv", index=False)
    return table
