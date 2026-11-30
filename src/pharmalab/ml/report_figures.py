from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem import Draw

from ..eda.figures import figure
from ..molecules import parse_smiles


_FEATURE_COLORS = {"descriptors": "#286486", "morgan": "#bf6624", "combined": "#4d7849"}
_SPECIAL_COLOR = "#79678d"


def _compressed_axis(axis, name, values):
    data = np.abs(np.asarray(values, dtype=float))
    nonzero = data[data > 0]
    if len(nonzero) and np.max(nonzero) > 30 * np.median(nonzero):
        getattr(axis, f"set_{name}scale")("asinh", linear_width=float(np.median(nonzero)))


def comparison_figures(directory: Path, scores: pd.DataFrame) -> None:
    labels = scores["model_name"] + " · " + scores["feature_set"]
    colors = scores["feature_set"].map(_FEATURE_COLORS).fillna(_SPECIAL_COLOR)
    size = (10, max(5, len(scores) * 0.26 + 1.4))
    for metric, label in (("validation_mae", "MAE, LogS"), ("validation_rmse", "RMSE, LogS"),
                          ("validation_r2", "R²")):
        with figure(directory / f"{metric}.png", "Качество на Validation", label, "", size) as ax:
            ax.barh(labels, scores[metric], color=colors, height=0.65)
            ax.invert_yaxis()
            ax.tick_params(axis="y", labelsize=8)
            _compressed_axis(ax, "x", scores[metric])
            ax.axvline(0, color="0.35", lw=0.7)
            ax.grid(axis="x", alpha=0.25)

    common = scores[scores["feature_set"].isin(_FEATURE_COLORS)]
    model_table = common.pivot(index="model_name", columns="feature_set", values="validation_mae")
    with figure(directory / "feature_sets.png", "Представление молекулы и ошибка на Validation",
                "MAE, LogS", "", (10, max(4.5, len(model_table) * 0.45))) as ax:
        for i, (name, color) in enumerate(_FEATURE_COLORS.items()):
            if name in model_table:
                ax.scatter(model_table[name], np.arange(len(model_table)) + (i - 1) * 0.16,
                           label=name, color=color, s=22)
        ax.set_yticks(np.arange(len(model_table)), model_table.index)
        ax.invert_yaxis()
        _compressed_axis(ax, "x", common["validation_mae"])
        ax.legend()
        ax.grid(axis="x", alpha=0.25)

    axes = (
        ("train_mae", "MAE на Train, LogS", "train_validation_mae"),
        ("fit_time_seconds", "Финальное обучение, с", "fit_time"),
        ("inference_median_ms", "Один прогноз по готовым признакам, мс (медиана)", "inference_time"),
        ("model_size_bytes", "Размер сохранённой модели, байт", "model_size"),
    )
    for metric, label, name in axes:
        with figure(directory / f"{name}.png", "Классические модели на Validation", label,
                    "MAE на Validation, LogS") as ax:
            for features, part in scores.groupby("feature_set", sort=True):
                ax.scatter(part[metric], part["validation_mae"], label=features, s=26, alpha=0.8,
                           color=_FEATURE_COLORS.get(features, _SPECIAL_COLOR))
            if metric == "train_mae":
                lo = min(0, scores[metric].min(), scores["validation_mae"].min())
                hi = max(scores[metric].max(), scores["validation_mae"].max())
                ax.plot([lo, hi], [lo, hi], color="0.45", lw=1, linestyle="--")
                _compressed_axis(ax, "x", scores[metric])
            elif scores[metric].gt(0).all():
                ax.set_xscale("log")
            _compressed_axis(ax, "y", scores["validation_mae"])
            ax.legend()
            ax.grid(alpha=0.2)


def diagnostic_figures(directory: Path, predictions: pd.DataFrame, label: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    actual, predicted = predictions["actual_logs"], predictions["predicted_logs"]
    with figure(directory / "parity.png", label, "Измеренный LogS", "Предсказанный LogS", (7, 7)) as ax:
        ax.scatter(actual, predicted, s=12, alpha=0.4, color="#286486", edgecolors="none")
        lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        pad = max(0.1, (hi - lo) * 0.03)
        limits = (lo - pad, hi + pad)
        ax.plot(limits, limits, "--", color="#71452e", lw=1)
        ax.set(xlim=limits, ylim=limits, aspect="equal")
    with figure(directory / "residual_histogram.png", label, "Измеренный − предсказанный LogS",
                "Число молекул") as ax:
        ax.hist(predictions["residual"], bins=35, color="#286486")
        ax.axvline(0, color="#71452e", lw=1)
    for x, y, x_label, name in (
        ("predicted_logs", "residual", "Предсказанный LogS", "residual_vs_prediction"),
        ("MolWt", "absolute_error", "Молярная масса, г/моль", "error_vs_weight"),
        ("MolLogP", "absolute_error", "Расчётный LogP", "error_vs_logp"),
        ("nearest_train_similarity", "absolute_error", "Максимальное сходство Танимото с Train", "error_vs_similarity"),
    ):
        y_label = "Измеренный − предсказанный LogS" if y == "residual" else "Абсолютная ошибка, LogS"
        with figure(directory / f"{name}.png", label, x_label, y_label) as ax:
            ax.scatter(predictions[x], predictions[y], s=12, alpha=0.4, color="#286486", edgecolors="none")
            if y == "residual":
                ax.axhline(0, color="#71452e", lw=1)
            if x == "nearest_train_similarity":
                ax.set_xlim(-0.02, 1.02)


def draw_difficult_molecules(path: Path, records: pd.DataFrame) -> None:
    images = [parse_smiles(s) for s in records["canonical_smiles"]]
    labels = [f"row {row.row_id}  |error| {row.absolute_error:.2f}"
              for row in records.itertuples(index=False)]
    image = Draw.MolsToGridImage(images, molsPerRow=4, subImgSize=(360, 250), legends=labels)
    image.save(path, dpi=(150, 150))
