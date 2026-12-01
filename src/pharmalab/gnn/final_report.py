from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ..ml.metrics import calculate_metrics
from ..optimization.applicability import SIMILARITY_LABELS, SIMILARITY_THRESHOLDS, similarity_bins
from ..optimization.bootstrap import paired_bootstrap_comparison
from ..optimization.uncertainty import evaluate_interval_coverage


def _metrics(actual, predicted, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    means = np.bincount(inverse, weights=np.abs(predicted - actual)) / np.bincount(inverse)
    return {**calculate_metrics(actual, predicted), "macro_group_mae": float(means.mean())}, unique, inverse, means


def cluster_metric_intervals(actual, predicted, groups, n_resamples, confidence_level, seed):
    actual, predicted, groups = map(np.asarray, (actual, predicted, groups))
    if (actual.shape != groups.shape or pd.isna(groups).any() or type(n_resamples) is not int
            or n_resamples < 1 or not 0 < confidence_level < 1):
        raise ValueError("Некорректные структурные группы или параметры бутстрэпа")
    point, distinct, inverse, group_mae = _metrics(actual, predicted, groups)
    draws = {name: [] for name in point}
    rng = np.random.default_rng(seed)
    indices = np.arange(len(actual))
    for _ in range(n_resamples):
        sample = rng.integers(len(distinct), size=len(distinct))
        weights = np.bincount(sample, minlength=len(distinct))
        selected = np.repeat(indices, weights[inverse])
        replicate = calculate_metrics(actual[selected], predicted[selected])
        replicate["macro_group_mae"] = float(group_mae[sample].mean())
        for name, value in replicate.items():
            if value is not None:
                draws[name].append(value)
    alpha = (1 - confidence_level) / 2
    rows = []
    for name, values in draws.items():
        low, high = np.quantile(values, [alpha, 1 - alpha]) if values else (None, None)
        rows.append({"metric": name, "estimate": point[name], "ci_lower": low, "ci_upper": high,
                     "confidence_level": confidence_level, "n_resamples": n_resamples, "valid_resamples": len(values),
                     "n_groups": len(distinct), "seed": seed})
    return point, rows


def _aligned(protocol, predictions, context, performance, calibration):
    ids = [candidate["id"] for candidate in protocol["candidate_artifacts"]]
    if (len(set(ids)) != len(ids) or protocol["primary_model"] not in ids or set(calibration) != set(ids)
            or set(performance.model_id) != set(ids) or set(predictions.model_id) != set(ids)):
        raise ValueError("Состав кандидатов расходится с зафиксированным протоколом")
    if (not context.index.is_unique or context.index.hasnans or context.index.dtype.kind not in "iu"
            or np.any(context.index < 0) or not len(context) or predictions.row_id.dtype.kind not in "iu"
            or predictions[["row_id", "model_id", "y_pred", "y_true"]].isna().any().any()
            or predictions.duplicated(["row_id", "model_id"]).any() or context.isna().any().any()):
        raise ValueError("Для каждого кандидата нужны уникальные row_id и полный контекст Test")
    if not set(context.group).issubset({f"G{i}" for i in range(1, 6)}):
        raise ValueError("Неизвестная группа достоверности AqSolDB")
    if (context.num_heavy_atoms.lt(0).any() or context.num_fragments.lt(1).any()
            or not pd.api.types.is_bool_dtype(context.has_charged_atoms)):
        raise ValueError("Некорректны сведения о размере, зарядах или числе фрагментов")
    truth = predictions.groupby("row_id").y_true
    if not truth.nunique().eq(1).all() or not np.isfinite(predictions[["y_true", "y_pred"]].to_numpy()).all():
        raise ValueError("Ожидаются конечные прогнозы и общая разметка Test")
    pred = predictions.pivot(index="row_id", columns="model_id", values="y_pred")
    if pred.isna().any().any() or not pred.index.equals(context.index.sort_values()):
        raise ValueError("Для каждого кандидата требуется полный набор одних и тех же строк Test")
    return truth.first().loc[pred.index].to_numpy(), pred[ids], context.loc[pred.index]


def _error_analysis(actual, predicted, frame):
    solubility = pd.cut(actual, [-np.inf, -4, -2, 0, np.inf], right=False, labels=["<−4", "[−4, −2)", "[−2, 0)", "≥0"])
    size = pd.cut(frame.num_heavy_atoms, [-1, 9, 19, 39, np.inf], labels=["0–9", "10–19", "20–39", "≥40"])
    sim = pd.Categorical.from_codes(similarity_bins(frame.similarity), SIMILARITY_LABELS, ordered=True)
    criteria = {"solubility": solubility, "similarity": sim, "reliability": pd.Categorical(frame.group, [f"G{i}" for i in range(1, 6)]),
                "heavy_atom_count": size, "charged_atoms": pd.Categorical(frame.has_charged_atoms, [False, True]),
                "net_charge": pd.Categorical(frame.formal_charge.ne(0), [False, True]),
                "multicomponent": pd.Categorical(frame.num_fragments.gt(1), [False, True]), "structural_group": frame.structural_group_id}
    errors = pd.DataFrame({"absolute_error": np.abs(predicted - actual), "squared_error": np.square(predicted - actual),
                           "bias": predicted - actual, "structural_group_id": frame.structural_group_id}, index=frame.index)
    tables = []
    for dimension, labels in criteria.items():
        by_group = errors.groupby(labels, observed=False)
        result = by_group.agg(count=("bias", "size"), n_groups=("structural_group_id", "nunique"),
                              mae=("absolute_error", "mean"), median_absolute_error=("absolute_error", "median"),
                              mse=("squared_error", "mean"), mean_bias=("bias", "mean"))
        result["rmse"] = np.sqrt(result.pop("mse"))
        result["limited_sample"] = result["count"] < 20
        if result["count"].sum() != len(actual):
            raise ValueError(f"Группировка {dimension} потеряла строки Test")
        tables.append(result.rename_axis("category").reset_index().assign(dimension=dimension))
    return pd.concat(tables, ignore_index=True)


def _intervals(pred, actual, similarity, calibration):
    bins = similarity_bins(similarity)
    summaries, bounds = [], []
    for key in pred:
        cal = calibration[key]
        if (list(cal["thresholds"]) != list(SIMILARITY_THRESHOLDS) or [b["category"] for b in cal["bins"]] != list(SIMILARITY_LABELS)
                or not 0 < cal["coverage"] < 1):
            raise ValueError(f"Калибровка {key} расходится с диапазонами сходства этапа 12")
        for method in ("global", "similarity"):
            quantiles = np.array([b["quantile"] for b in cal["bins"]], dtype=float)
            radius = np.full(len(actual), cal["global_quantile"]) if method == "global" else quantiles[bins]
            if not np.isfinite(radius).all() or (radius < 0).any():
                raise ValueError(f"Неверная ширина интервала {key}")
            lo, hi = pred[key].to_numpy() - radius, pred[key].to_numpy() + radius
            bounds.append(pd.DataFrame({"row_id": pred.index, "model_id": key, f"{method}_lower": lo, f"{method}_upper": hi}))
            for i, label in enumerate(("all", *SIMILARITY_LABELS)):
                mask = np.ones(len(bins), dtype=bool) if i == 0 else bins == i - 1
                coverage = (evaluate_interval_coverage(actual[mask], lo[mask], hi[mask]) if mask.any() else
                            {"count": 0, "coverage_probability": None, "mean_prediction_interval_width": None})
                summaries.append({"model_id": key, "method": method, "similarity_bin": label, "target_coverage": cal["coverage"],
                                  "global_fallback": method == "similarity" and i > 0 and bool(cal["bins"][i - 1]["fallback"]), **coverage})
    limits = pd.concat(bounds[::2]).merge(pd.concat(bounds[1::2]), on=["model_id", "row_id"], validate="one_to_one")
    return pd.DataFrame(summaries), limits


def _figures(directory, leaderboard, intervals, errors, primary, actual, predicted):
    directory.mkdir(exist_ok=True)
    table = intervals.loc[intervals.metric.eq("mae")].set_index("model_id").loc[leaderboard.model_id]
    labels = table.index.tolist()
    fig = Figure(figsize=(10, max(3.2, 0.50 * len(labels) + 1.4)), layout="constrained", dpi=150)
    ax = fig.subplots()
    ax.hlines(range(len(labels)), table.ci_lower, table.ci_upper, color="#337987", linewidth=2)
    ax.scatter(table.estimate, range(len(labels)), c=["#b45c2b" if key == primary else "#28485d" for key in labels])
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("MAE на Test, LogS")
    fig.savefig(directory / "test_mae_intervals.png")
    fig = Figure(figsize=(7, 6), layout="constrained", dpi=150)
    ax = fig.subplots()
    ax.scatter(actual, predicted, s=12, color="#285f76", alpha=.4)
    lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    ax.plot([lo, hi], [lo, hi], "--", color="0.45")
    ax.set(xlabel="Экспериментальный LogS", ylabel="Прогноз LogS", aspect="equal", title=primary)
    fig.savefig(directory / "primary_prediction.png")
    fig = Figure(figsize=(7, 4), layout="constrained", dpi=150)
    ax = fig.subplots()
    subset = errors[errors.dimension.eq("similarity")]
    ax.bar(range(len(subset)), subset.mae, color="#337987")
    ax.set_xticks(range(len(subset)), ["<0,30", "0,30–0,50", "0,50–0,70", "0,70–0,85", "≥0,85"])
    ax.set(xlabel="Максимальное сходство Танимото с Train", ylabel="MAE основной модели, LogS")
    fig.savefig(directory / "primary_error_by_similarity.png")


def _conclusions(protocol, board, intervals, comparisons, coverage, errors):
    primary = protocol["primary_model"]
    row = board.set_index("model_id").loc[primary]
    ci = intervals.loc[intervals.model_id.eq(primary) & intervals.metric.eq("mae")].iloc[0]
    empirical = coverage.loc[coverage.model_id.eq(primary) & coverage.method.eq("similarity") & coverage.similarity_bin.eq("all")].iloc[0]
    lines = ["# Отложенная оценка AqSolDB", "",
             f"Основная модель `{primary}` была выбрана по Validation до открытия Test. "
             f"На {int(row['count'])} соединениях из {int(row['n_groups'])} структурных групп MAE составила {row.mae:.4f} LogS "
             f"({ci.confidence_level:.0%} интервал от {ci.ci_lower:.4f} до {ci.ci_upper:.4f}). "
             f"RMSE составила {row.rmse:.4f}, медианная абсолютная ошибка {row.median_absolute_error:.4f} "
             f"и среднее смещение прогноза {row.mean_bias:+.4f} LogS. При равном весе каждой группы MAE равна {row.macro_group_mae:.4f}."]
    if pd.notna(row.get("validation_mae")):
        lines.extend(["", f"На Validation MAE основной модели составляла {row.validation_mae:.4f} LogS. "
                      f"Разность между Test и Validation составила {row.mae - row.validation_mae:+.4f} LogS. "
                      "Эти оценки получены на разных структурных группах."])
    lines.extend(["", "## Заранее заданные сравнения", "",
                  f"В каждом из {ci.n_resamples} повторов бутстрэпа группы структур выбирались с возвращением. "
                  "Каждая сравниваемая пара получала одну и ту же выборку. Отрицательная разность соответствует меньшей MAE первой модели.", "",
                  "| Первая модель | Вторая модель | Разность MAE, LogS | Интервал |", "| --- | --- | ---: | ---: |"])
    for p in comparisons.itertuples():
        lines.append(f"| {p.model_a} | {p.model_b} | {p.delta_mae:+.4f} | [{p.ci_lower:+.4f}, {p.ci_upper:+.4f}] |")
    lines.extend(["", "Интервалы относятся к отдельным заранее заданным сравнениям. Интервал, включающий ноль, "
                  "совместим с обоими направлениями разности средних ошибок.", "", "## Область применимости", "",
                  f"Интервалы основной модели, откалиброванные по OOF-остаткам Train с учётом сходства, покрыли "
                  f"{empirical.coverage_probability:.1%} наблюдений Test при целевом уровне {empirical.target_coverage:.0%}. "
                  f"Их средняя полная ширина составила {empirical.mean_prediction_interval_width:.3f} LogS."])
    lines.extend(["", "В таблице приведены категории с наибольшей MAE среди подгрупп, содержащих от 20 соединений. "
                  "Сводка по всем категориям, включая малочисленные, приведена в `error_analysis.csv`.", "",
                  "| Группировка | Категория | Соединения | MAE, LogS |", "| --- | --- | ---: | ---: |"])
    for dimension, title in (("solubility", "LogS"), ("similarity", "Сходство с Train"), ("reliability", "Достоверность AqSolDB"),
                             ("heavy_atom_count", "Число тяжёлых атомов"), ("charged_atoms", "Есть заряженные атомы"),
                             ("multicomponent", "Есть несколько компонентов")):
        eligible = errors.loc[errors.dimension.eq(dimension) & ~errors.limited_sample]
        if eligible.empty:
            continue
        worst = eligible.loc[eligible.mae.idxmax()]
        label = {True: "да", False: "нет"}.get(worst.category, worst.category)
        lines.append(f"| {title} | {label} | {int(worst['count'])} | {worst.mae:.3f} |")
    lines.extend(["", "Доли покрытия и ошибки в малочисленных группах чувствительны к отдельным соединениям. "
                  "Основное разбиение оценивает перенос на отложенные структурные группы внутри AqSolDB. "
                  "Внешняя валидация на другом экспериментальном источнике остаётся открытой. Модели используют структуру "
                  "без измеренных pH, температуры и кристаллической формы вещества. Причину ошибки отдельного соединения "
                  "по этому эксперименту установить нельзя.", ""])
    return "\n".join(lines)


def write_final_report(output: Path, protocol: dict, predictions: pd.DataFrame, context: pd.DataFrame,
                       performance: pd.DataFrame, calibration: dict) -> None:
    actual, pred, metadata = _aligned(protocol, predictions, context, performance, calibration)
    primary = protocol["primary_model"]
    groups = metadata.structural_group_id.to_numpy()
    settings = {"n_resamples": protocol["bootstrap_resamples"], "confidence_level": protocol["confidence_level"], "seed": protocol["seed"]}
    leaderboard, intervals = [], []
    for candidate in protocol["candidate_artifacts"]:
        key = candidate["id"]
        point, details = cluster_metric_intervals(actual, pred[key].to_numpy(), groups, **settings)
        leaderboard.append({"model_id": key, "roles": ", ".join(candidate["roles"]), "is_primary": key == primary,
                            "count": len(actual), "n_groups": details[0]["n_groups"], "validation_mae": candidate.get("validation_mae"), **point})
        intervals.extend({"model_id": key, **rec} for rec in details)
    paired = []
    for a, b in protocol["comparisons"]:
        if a == b or a not in pred or b not in pred:
            raise ValueError(f"Неизвестная или повторяющаяся модель в паре {a}, {b}")
        paired.append({"model_a": a, "model_b": b, **paired_bootstrap_comparison(actual, pred[a], pred[b], groups, **settings)})
    pairs = pd.DataFrame(paired, columns=["model_a", "model_b", "mae_a", "mae_b", "delta_mae", "ci_lower", "ci_upper", "n_groups",
                                          "n_resamples", "confidence_level", "seed"])
    board = pd.DataFrame(leaderboard).sort_values(["mae", "model_id"])
    ci_table = pd.DataFrame(intervals)
    errors = _error_analysis(actual, pred[primary].to_numpy(), metadata)
    coverage, limits = _intervals(pred, actual, metadata.similarity.to_numpy(), calibration)
    details = predictions.merge(limits, on=["model_id", "row_id"], validate="one_to_one").merge(
        metadata.rename_axis("row_id"), on="row_id", validate="many_to_one")
    details["residual"] = details.y_true - details.y_pred
    details["absolute_error"] = details.residual.abs()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("test_leaderboard", board), ("test_predictions", details.sort_values(["model_id", "row_id"])),
                        ("bootstrap_intervals", ci_table), ("paired_comparisons", pairs), ("error_analysis", errors.assign(model_id=primary)),
                        ("interval_coverage", coverage), ("performance", performance)):
        table.to_csv(output / f"{name}.csv", index=False)
    _figures(output / "figures", board, ci_table, errors, primary, actual, pred[primary].to_numpy())
    (output / "research_conclusions.md").write_text(_conclusions(protocol, board, ci_table, pairs, coverage, errors), encoding="utf-8")
