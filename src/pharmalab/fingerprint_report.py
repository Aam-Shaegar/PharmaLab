import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns

from .fingerprints import MORGAN_CONFIG, extract_fingerprint, tanimoto_similarity


REFERENCE_SMILES = {
    "Этанол": "CCO",
    "Пропан-1-ол": "CCCO",
    "Бутан-1-ол": "CCCCO",
    "Пентан-1-ол": "CCCCCO",
    "Диметиловый эфир": "COC",
    "Бензол": "c1ccccc1",
    "Толуол": "Cc1ccccc1",
    "Фенол": "Oc1ccccc1",
    "Циклогексан": "C1CCCCC1",
    "Аспирин": "CC(=O)Oc1ccccc1C(=O)O",
}


def duplicate_fingerprints(matrix: np.ndarray, structures: pd.DataFrame) -> pd.DataFrame:
    packed = np.packbits(matrix, axis=1)
    _, group, sizes = np.unique(packed, axis=0, return_inverse=True, return_counts=True)
    repeated = sizes[group] > 1
    rows = structures.loc[repeated, ["row_id", "ID", "canonical_smiles"]].copy()
    groups = rows.groupby(group[repeated], sort=False)
    rows["group_id"] = groups["row_id"].transform("min")
    rows["group_size"] = sizes[group[repeated]]
    rows["unique_structures"] = groups["canonical_smiles"].transform("nunique")
    rows["is_collision"] = rows["unique_structures"] > 1
    return rows.sort_values(["group_id", "row_id"])


def reference_similarities() -> pd.DataFrame:
    fingerprints = [extract_fingerprint(smiles) for smiles in REFERENCE_SMILES.values()]
    matrix = [[tanimoto_similarity(a, b) for b in fingerprints] for a in fingerprints]
    return pd.DataFrame(matrix, index=REFERENCE_SMILES.keys(), columns=REFERENCE_SMILES.keys())


def plot_histograms(directory: Path, active: np.ndarray, bit_counts: np.ndarray) -> None:
    figure = Figure(figsize=(10, 6), dpi=150, layout="constrained")
    ax = figure.subplots()
    low = int(active.min()) if active.size else 0
    high = int(active.max()) if active.size else 0
    step = max(1, (high - low) // 100 + 1)
    edges = np.arange(low, high + step + 1, step) - 0.5
    ax.hist(active, bins=edges, color="#286486", linewidth=0.4, edgecolor="white")
    ax.set(title="Число активных битов в молекуле", xlabel="Активные биты", ylabel="Число молекул")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.savefig(directory / "active_bits_histogram.png")

    figure = Figure(figsize=(10, 6), dpi=150, layout="constrained")
    ax = figure.subplots()
    minimum, maximum = int(bit_counts.min()), int(bit_counts.max())
    bins = np.unique(np.floor(np.geomspace(minimum + 1, maximum + 2, 36)) - 1)
    ax.hist(bit_counts, bins=bins, color="#286486", linewidth=0.6, edgecolor="white")
    ax.set_xscale("symlog", linthresh=1)
    ticks = [n for n in (0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if minimum <= n <= maximum]
    if not ticks:
        ticks = [minimum]
    ax.set_xticks(ticks, labels=[str(n) for n in ticks])
    ax.set(title="Частота структурных битов", xlabel="Число молекул с установленным битом",
           ylabel="Число битов в интервале")
    figure.savefig(directory / "bit_frequency_histogram.png")


def plot_similarities(path: Path, similarities: pd.DataFrame) -> None:
    figure = Figure(figsize=(10, 8), dpi=150, layout="constrained")
    ax = figure.subplots()
    sns.heatmap(similarities, ax=ax, vmin=0, vmax=1, cmap="Blues", square=True, annot=True,
                fmt=".2f", annot_kws={"size": 9}, cbar_kws={"label": "Коэффициент Танимото"})
    ax.tick_params(axis="y", labelrotation=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    ax.set_title("Сходство молекул по отпечаткам Morgan")
    figure.savefig(path)


def conclusions(stats: dict, repeats: pd.DataFrame, similarity: pd.DataFrame) -> str:
    rows, bits = stats["matrix_shape"]
    lines = ["# Структурные отпечатки AqSolDB", ""]
    if rows:
        lines.extend([
            f"Для {rows} структур рассчитаны битовые векторы длиной {bits}. "
            f"На молекулу приходится в среднем {stats['mean_active_bits']:.2f} активных битов "
            f"при медиане {stats['median_active_bits']:g} и диапазоне "
            f"от {stats['min_active_bits']} до {stats['max_active_bits']}. "
            f"Доля единиц составляет {stats['density']:.2%}.",
            "",
            f"Количество постоянных позиций — {stats['constant_bits']}, "
            f"включая {stats['unused_bits']} неиспользованных. "
            "Частоты рассчитаны на всём наборе для описания данных. "
            "Позиции для обучения сохраняются в исходном порядке.",
            "",
        ])
    lines.extend([
        f"Различных битовых векторов — {stats['unique_fingerprints']}. "
        f"Групп совпадающих отпечатков — {stats['duplicate_fingerprint_groups']}. "
        f"Число входящих в них записей — {stats['duplicate_rows']}. "
        f"Число групп, в которых совпали отпечатки разных канонических SMILES, — {stats['collision_groups']}.",
        "",
    ])
    collisions = repeats.loc[repeats["is_collision"]]
    if not collisions.empty:
        example = collisions.loc[collisions["group_id"].eq(collisions["group_id"].iloc[0])]
        first, second = example.drop_duplicates("canonical_smiles").iloc[:2].itertuples(index=False)
        lines.extend([
            f"Например, записи {first.ID} и {second.ID} имеют разные канонические SMILES "
            "и один отпечаток. Ограниченный радиус охватывает локальные окружения, бинарное "
            "кодирование теряет их кратность, а свёртка в фиксированную длину допускает "
            "попадание разных окружений в одну позицию. Для поиска повторов структур нужен "
            "молекулярный идентификатор.",
            "",
        ])
    lower = similarity.where(np.tril(np.ones(similarity.shape, dtype=bool), k=-1)).stack()
    pair = lower.idxmax()
    lines.extend([
        f"Среди десяти контрольных соединений наибольшее попарное сходство "
        f"({lower.max():.3f}) отмечено у пары «{pair[0]}» и «{pair[1]}». "
        "Коэффициент измеряет долю общих активных позиций в их объединении. "
        "Для проверки связи структурного сходства с растворимостью нужны значения LogS.",
    ])
    return "\n".join(lines) + "\n"


def write_reports(directory: Path, matrix: np.ndarray, structures: pd.DataFrame) -> None:
    if matrix.shape != (len(structures), MORGAN_CONFIG["fingerprint_size"]):
        raise ValueError("Размеры матрицы отпечатков и таблицы структур не согласованы")
    if matrix.dtype != np.uint8 or matrix.max(initial=0) > 1:
        raise ValueError("Ожидается бинарная матрица uint8")
    if structures["row_id"].hasnans or not structures["row_id"].is_unique:
        raise ValueError("Строки матрицы должны иметь уникальные непустые row_id")
    rows, bits = matrix.shape
    active = matrix.sum(axis=1, dtype=np.int64)
    counts = matrix.sum(axis=0, dtype=np.int64)
    unused = counts == 0
    constant = (unused | (counts == rows)) & bool(rows)
    density = float(active.sum()) / matrix.size if rows else None
    frequencies = pd.DataFrame({
        "bit": np.arange(bits), "active_count": counts,
        "frequency": counts / rows if rows else np.nan, "is_constant": constant, "is_unused": unused,
    })
    repeats = duplicate_fingerprints(matrix, structures)
    duplicate_groups = repeats["group_id"].nunique()
    excess_rows = len(repeats) - duplicate_groups
    stats = {
        "matrix_shape": [rows, bits],
        "mean_active_bits": float(active.mean()) if rows else None,
        "median_active_bits": float(np.median(active)) if rows else None,
        "min_active_bits": int(active.min()) if rows else None,
        "max_active_bits": int(active.max()) if rows else None,
        "density": density,
        "sparsity": 1 - density if rows else None,
        "constant_bits": int(constant.sum()) if rows else None,
        "unused_bits": int(unused.sum()),
        "unique_fingerprints": rows - excess_rows,
        "duplicate_fingerprint_groups": duplicate_groups,
        "duplicate_rows": len(repeats),
        "excess_duplicate_rows": excess_rows,
        "collision_groups": repeats.loc[repeats["is_collision"], "group_id"].nunique(),
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "statistics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    frequencies.to_csv(directory / "bit_frequency.csv", index=False)
    repeats.to_csv(directory / "duplicate_fingerprints.csv", index=False)
    plot_histograms(directory, active, counts)
    similarity = reference_similarities()
    similarity.to_csv(directory / "tanimoto_matrix.csv", index_label="molecule")
    plot_similarities(directory / "tanimoto_heatmap.png", similarity)
    (directory / "conclusions.md").write_text(conclusions(stats, repeats, similarity), encoding="utf-8")
