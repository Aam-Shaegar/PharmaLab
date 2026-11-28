from itertools import combinations
from pathlib import Path

import pandas as pd

from ..schema import DESCRIPTOR_COLUMNS


def write_conclusions(
    path: Path, stats: dict, columns: pd.DataFrame, duplicates: dict,
    groups: pd.DataFrame, correlations: dict[str, pd.DataFrame],
) -> None:
    lines = [
        "# Водная растворимость в AqSolDB",
        "",
        f"Строк в таблице — {stats['valid_count'] + stats['invalid_count']}, "
        f"конечных числовых значений LogS — {stats['valid_count']}. "
        f"Диапазон составляет от {stats['min']:.3f} до {stats['max']:.3f}, "
        f"среднее {stats['mean']:.3f}, медиана {stats['median']:.3f}. "
        f"Центральная половина наблюдений лежит между {stats['quantiles']['0.25']:.3f} "
        f"и {stats['quantiles']['0.75']:.3f} LogS.",
        "",
        "| Интервал LogS | Число записей | Доля измерений |",
        "|---|---:|---:|",
    ]
    for interval, count in stats["solubility_ranges"].items():
        lines.append(f"| `{interval}` | {count} | {100 * count / stats['valid_count']:.1f}% |")
    lines.extend([
        "",
        f"Число наблюдений за границами 1,5 IQR ({stats['lower_fence']:.3f}, "
        f"{stats['upper_fence']:.3f}) — {stats['outlier_count']}. "
        "Они сохранены для проверки по первичным источникам.",
        "",
        "## Повторы и качество данных",
        "",
        f"Число полных повторов строк — {duplicates['identical_rows']}. "
        f"Среди непустых идентификаторов избыточных строк по ID — {duplicates['ID']}, "
        f"по исходному SMILES — {duplicates['SMILES']}, по InChIKey — {duplicates['InChIKey']}. "
        f"Групп с разными измеренными LogS по одному SMILES — {duplicates['conflicting_SMILES']}, "
        f"по одному InChIKey — {duplicates['conflicting_InChIKey']}.",
        "",
        f"Пустых ячеек — {columns['missing_count'].sum()}, бесконечных значений — "
        f"{columns['infinite_count'].sum()}. При одном наблюдении в поле SD встретилось "
        f"{groups['sd_singleton_zero_count'].sum()} нулей. Разброс повторных измерений для "
        f"этих записей оценить нельзя. Отрицательных SD — {groups['sd_negative_count'].sum()}.",
        "",
        "## Связь структуры с растворимостью",
        "",
        "Три дескриптора с наибольшей абсолютной корреляцией с LogS по каждому методу.",
        "",
        "| Метод | Дескриптор | Коэффициент |",
        "|---|---|---:|",
    ])
    for method, matrix in correlations.items():
        name = {"pearson": "Пирсон", "spearman": "Спирмен"}[method]
        coefficients = matrix["Solubility"].drop("Solubility").dropna()
        for descriptor in coefficients.abs().nlargest(3).index:
            lines.append(f"| {name} | {descriptor} | {coefficients[descriptor]:.3f} |")

    lines.extend([
        "",
        "Пары дескрипторов с абсолютным коэффициентом от 0,9 хотя бы по одному методу.",
        "",
        "| Первый дескриптор | Второй дескриптор | Пирсон | Спирмен |",
        "|---|---|---:|---:|",
    ])
    for left, right in combinations(DESCRIPTOR_COLUMNS, 2):
        pearson = correlations["pearson"].at[left, right]
        spearman = correlations["spearman"].at[left, right]
        if abs(pearson) >= 0.9 or abs(spearman) >= 0.9:
            lines.append(f"| {left} | {right} | {pearson:.3f} | {spearman:.3f} |")

    lines.extend([
        "",
        "## Гипотезы для проверки",
        "",
        "На обучающей выборке стоит проверить, даёт ли каждый из сильно связанных "
        "дескрипторов дополнительную информацию модели. Второй вопрос — как меняется "
        "ошибка на группах с разным числом повторных измерений и разным SD. "
        "История измерений доступна для анализа ошибок, для нового соединения таких сведений обычно нет.",
        "",
        "Набор объединяет измерения из разных исследований. Полных сведений о pH, "
        "температуре и физической форме вещества для каждой строки нет. Для оценки "
        "обобщения на новые каркасы выбор признаков, преобразований и моделей "
        "предстоит проводить только на обучающей части scaffold split.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
