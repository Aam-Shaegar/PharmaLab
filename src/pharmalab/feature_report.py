import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, source_row_ids


def compare_descriptors(source: pd.DataFrame, calculated: pd.DataFrame) -> pd.DataFrame:
    original = source.set_index(source_row_ids(source))
    values = calculated.set_index(source_row_ids(calculated))
    original = original.loc[values.index, list(FEATURE_NAMES)]
    rows = []
    for name in FEATURE_NAMES:
        measured = pd.to_numeric(original[name], errors="coerce").to_numpy(dtype=float)
        computed = values[name].to_numpy(dtype=float)
        valid = np.isfinite(measured) & np.isfinite(computed)
        differences = np.abs(computed[valid] - measured[valid])
        matches = np.isclose(computed[valid], measured[valid], rtol=1e-5, atol=1e-6)
        rows.append({
            "feature": name,
            "comparable_count": len(differences),
            "mean_absolute_difference": differences.mean() if differences.size else np.nan,
            "median_absolute_difference": np.median(differences) if differences.size else np.nan,
            "max_absolute_difference": differences.max() if differences.size else np.nan,
            "match_count": int(matches.sum()),
            "match_percent": 100 * matches.mean() if matches.size else np.nan,
        })
    return pd.DataFrame(rows)


def feature_statistics(values: pd.DataFrame) -> pd.DataFrame:
    lower, upper = values.quantile([0.25, 0.75]).to_numpy()
    iqr = upper - lower
    return pd.DataFrame({
        "min": values.min(),
        "max": values.max(),
        "mean": values.mean(),
        "median": values.median(),
        "variance": values.var(ddof=1),
        "unique_count": values.nunique(),
        "zero_count": values.eq(0).sum(),
        "iqr_outlier_count": ((values < lower - 1.5 * iqr) | (values > upper + 1.5 * iqr)).sum(),
        "is_constant": values.nunique() == 1,
    }).rename_axis("feature")


def conclusions(statistics: pd.DataFrame, comparison: pd.DataFrame, values: pd.DataFrame) -> str:
    constants = statistics.index[statistics["is_constant"]].tolist()
    disagree = comparison.loc[comparison["match_count"] < comparison["comparable_count"]]
    correlations = values.corr("pearson").abs()
    pairs = [
        f"- {left} и {right} — {correlations.at[left, right]:.3f}."
        for i, left in enumerate(FEATURE_NAMES)
        for right in FEATURE_NAMES[i + 1:]
        if correlations.at[left, right] >= 0.9
    ]
    parts = [
        "# Дескрипторы AqSolDB",
        f"Получено {len(values)} полных векторов по {len(FEATURE_NAMES)} признаков. "
        f"Число константных столбцов — {len(constants)}. "
        "Дисперсия выборочная. Выбросы посчитаны по границам 1,5 IQR и сохранены в выборке.",
        "## Сопоставление с опубликованными значениями",
        "Совпадение проверено по исходному номеру строки при rtol = 1e-5 и atol = 1e-6.",
        "\n".join(
            f"- {r.feature} — {r.comparable_count - r.match_count} расхождений, "
            f"максимальная абсолютная разность {r.max_absolute_difference:.6g}."
            for r in disagree.itertuples()
        ),
        "Разбор расхождений на контрольных соединениях приведён в "
        "[описании дескрипторов](../../docs/descriptors.md).",
        "## Связанные признаки",
        "Для следующих пар абсолютная корреляция Пирсона достигает 0,9 или выше.",
        "\n".join(pairs),
        "Расчёт сохраняет все 17 признаков. Пригодность отбора и масштабирования "
        "предстоит проверить на обучающей выборке после scaffold split.",
    ]
    return "\n\n".join(part for part in parts if part) + "\n"
