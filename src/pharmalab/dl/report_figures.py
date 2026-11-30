from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from ..eda.figures import figure


_CURVES = (
    ("train_loss", "Потери на Train"),
    ("validation_loss", "Потери на контрольном фолде"),
    ("validation_mae", "MAE контрольного фолда, LogS"),
    ("learning_rate", "Скорость обучения"),
    ("mean_gradient_norm", "Средняя норма градиента"),
    ("max_gradient_norm", "Максимальная норма градиента"),
    ("clip_frequency", "Доля обновлений с ограничением градиента"),
    ("epoch_time_seconds", "Продолжительность эпохи, с"),
)
_COLORS = ("#286486", "#a0481b", "#487241")


def learning_curves(path: Path, label: str, histories: dict) -> None:
    canvas = Figure(figsize=(12, 12), layout="constrained", dpi=150)
    axes = canvas.subplots(4, 2, sharex=True).flat
    for ax, (column, title) in zip(axes, _CURVES, strict=True):
        for fold, (history, best) in histories.items():
            color = _COLORS[fold]
            ax.plot(history.epoch, history[column], color=color, label=f"Фолд {fold + 1}", linewidth=1.3)
            if column == "validation_mae":
                ax.scatter(best, history.loc[history.epoch.eq(best), column], color=color, s=28, zorder=3)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.22)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        if column == "clip_frequency":
            ax.set_ylim(-.02, 1.02)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if column == "train_loss":
            ax.legend()
    canvas.supxlabel("Эпоха")
    canvas.suptitle(label)
    canvas.savefig(path)


def validation_figures(directory: Path, frame, label: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    actual, pred = frame.actual_logs, frame.predicted_logs
    with figure(directory / "parity.png", label, "Измеренный LogS", "Прогноз LogS", (7, 7)) as ax:
        lo, hi = min(actual.min(), pred.min()), max(actual.max(), pred.max())
        pad = max(.1, (hi - lo) * .03)
        limits = lo - pad, hi + pad
        ax.plot(limits, limits, color="#934b2b", linestyle="--", linewidth=1)
        ax.scatter(actual, pred, s=14, alpha=.42, color=_COLORS[0], edgecolors="none")
        ax.set(xlim=limits, ylim=limits, aspect="equal")
    with figure(directory / "residual_histogram.png", label, "Измеренный LogS − прогноз", "Число молекул") as ax:
        ax.hist(frame.residual, bins=35, color=_COLORS[0])
        ax.axvline(0, color="#934b2b", linewidth=1)
    with figure(directory / "residual_vs_prediction.png", label, "Прогноз LogS", "Измеренный LogS − прогноз") as ax:
        ax.scatter(pred, frame.residual, s=14, color=_COLORS[0], alpha=.42, edgecolors="none")
        ax.axhline(0, color="#934b2b", linewidth=1)
    with figure(directory / "error_vs_similarity.png", label, "Максимальное сходство Танимото с Train",
                "Абсолютная ошибка, LogS") as ax:
        ax.scatter(frame.nearest_train_similarity, frame.absolute_error, s=14, color=_COLORS[0],
                   alpha=.42, edgecolors="none")
        ax.set_xlim(-.02, 1.02)


def cost_figures(directory: Path, scores) -> None:
    for column, name, axis in (("parameter_count", "parameters", "Обучаемые параметры"),
                               ("fit_time_seconds", "training_time", "Финальное обучение, с")):
        with figure(directory / f"mae_vs_{name}.png", "Архитектуры MLP на Validation", axis, "MAE, LogS") as ax:
            for color, (features, rows) in zip(_COLORS, scores.groupby("feature_set")):
                rows = rows.sort_values("parameter_count")
                ax.plot(rows[column], rows.validation_mae, "o-", label=features, color=color, alpha=.85)
                for row in rows.itertuples():
                    ax.annotate(row.architecture, (getattr(row, column), row.validation_mae),
                                textcoords="offset points", xytext=(3, 4), fontsize=8)
            if np.all(scores[column] > 0):
                ax.set_xscale("log")
            ax.margins(.12)
            ax.grid(axis="y", alpha=.22)
            ax.legend()
