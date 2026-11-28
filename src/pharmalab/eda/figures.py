from contextlib import contextmanager
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from .statistics import GROUPS, finite_numeric


LOGS = "LogS = log₁₀(S / (1 моль/л))"
BLUE = "#286486"


@contextmanager
def figure(path: Path, title: str, xlabel: str, ylabel: str, size=(10, 6)):
    canvas = Figure(figsize=size, dpi=150, layout="constrained")
    ax = canvas.subplots()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    yield ax
    canvas.savefig(path)


def write_figures(
    path: Path, data: pd.DataFrame, target: pd.Series, columns: pd.DataFrame,
    groups: pd.DataFrame, matrices: dict[str, pd.DataFrame],
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    measured = target.dropna()
    with figure(path / "logs_histogram.png", "Распределение водной растворимости", LOGS, "Число записей") as ax:
        ax.hist(measured, bins=50, color=BLUE, edgecolor="white", linewidth=0.5)

    with figure(path / "logs_boxplot.png", "Разброс водной растворимости", LOGS, "Набор данных") as ax:
        ax.boxplot(measured, orientation="horizontal", tick_labels=["AqSolDB"], whis=1.5)

    with figure(path / "logs_ecdf.png", "Накопленное распределение LogS", LOGS, "Доля записей") as ax:
        ax.ecdf(measured, color=BLUE)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)

    with figure(path / "reliability_groups.png", "Группы достоверности AqSolDB", "Группа", "Число записей") as ax:
        bars = ax.bar(groups.index, groups["count"], color=BLUE)
        ax.bar_label(bars, padding=3)
        ax.margins(y=0.1)

    with figure(path / "logs_by_group.png", "Водная растворимость по группам", "Группа", LOGS) as ax:
        by_group = [target[data["Group"].eq(group)].dropna() for group in GROUPS]
        ax.boxplot(by_group, tick_labels=GROUPS, whis=1.5)
        ax.grid(axis="y", alpha=0.2)

    with figure(path / "missing_values.png", "Пропуски в исходных данных", "Число пропусков", "Столбец") as ax:
        ax.barh(columns.index, columns["missing_count"], color=BLUE)
        ax.plot(columns["missing_count"], columns.index, "o", color=BLUE, ms=3)
        ax.tick_params(axis="y", labelsize=8)
        ax.invert_yaxis()
        maximum = max(1, int(columns["missing_count"].max()))
        ax.set_xlim(-0.02 * maximum, maximum * 1.05)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="x", alpha=0.2)

    for method, matrix in matrices.items():
        name = {"pearson": "Пирсона", "spearman": "Спирмена"}[method]
        with figure(path / f"correlation_{method}.png", f"Корреляция {name}", "Признак", "Признак", (14, 12)) as ax:
            sns.heatmap(
                matrix, ax=ax, vmin=-1, vmax=1, center=0, cmap="vlag", square=True,
                mask=np.triu(np.ones(matrix.shape, dtype=bool), k=1),
                annot=True, fmt=".2f", annot_kws={"size": 7},
                cbar_kws={"label": f"Коэффициент {name}", "shrink": 0.8},
            )
            ax.set(xlabel="Признак", ylabel="Признак")
            ax.tick_params(axis="both", labelsize=9)
            ax.tick_params(axis="x", labelrotation=90)
            ax.tick_params(axis="y", labelrotation=0)

    scatter_labels = {
        "MolWt": "Молярная масса, г/моль",
        "MolLogP": "Расчётный logP",
        "TPSA": "Топологическая полярная площадь поверхности, Å²",
        "HeavyAtomCount": "Число тяжёлых атомов",
    }
    for descriptor, label in scatter_labels.items():
        with figure(path / f"scatter_{descriptor}.png", f"{descriptor} и водная растворимость", label, LOGS) as ax:
            x = finite_numeric(data[descriptor])
            style = {"s": 9, "alpha": 0.3, "linewidths": 0, "color": BLUE}
            ax.scatter(x, target, **style)
            lower, upper = x.quantile([0.01, 0.99])
            if 0 < upper - lower < (x.max() - x.min()) / 2:
                detail = ax.inset_axes([0.58, 0.53, 0.38, 0.38])
                detail.scatter(x, target, **style)
                detail.set_xlim(lower, upper)
                detail.set_ylim(ax.get_ylim())
                detail.set_title("От 1-го до 99-го процентиля по X", fontsize=9)
                detail.tick_params(labelsize=8)
