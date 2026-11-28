import json

import numpy as np
import pandas as pd

from ..schema import DESCRIPTOR_COLUMNS


GROUPS = ("G1", "G2", "G3", "G4", "G5")
QUANTILES = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)


def finite_numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def column_summary(data: pd.DataFrame) -> pd.DataFrame:
    columns = pd.DataFrame(index=data.columns)
    columns.index.name = "column"
    columns["dtype"] = data.dtypes.astype(str)
    columns["missing_count"] = data.isna().sum()
    columns["missing_percent"] = 100 * columns["missing_count"] / len(data)
    columns["unique_count"] = data.nunique()
    columns["infinite_count"] = data.apply(
        lambda values: np.isinf(pd.to_numeric(values, errors="coerce")).sum()
    )
    return columns


def target_statistics(values: pd.Series) -> dict:
    target = finite_numeric(values).dropna()
    if target.empty:
        raise ValueError("В Solubility нет конечных числовых значений")
    quantiles = target.quantile(QUANTILES)
    iqr = quantiles[0.75] - quantiles[0.25]
    lower = quantiles[0.25] - 1.5 * iqr
    upper = quantiles[0.75] + 1.5 * iqr
    moments = {
        "mean": target.mean(),
        "median": target.median(),
        "variance": target.var(ddof=1),
        "std": target.std(ddof=1),
        "skewness": target.skew(),
        "kurtosis_fisher": target.kurt(),
    }
    return {
        "valid_count": len(target),
        "invalid_count": len(values) - len(target),
        **{key: float(value) if pd.notna(value) else None for key, value in moments.items()},
        "min": float(target.min()),
        "max": float(target.max()),
        "quantiles": {f"{q:.2f}": float(quantiles[q]) for q in QUANTILES},
        "iqr": float(iqr),
        "lower_fence": float(lower),
        "upper_fence": float(upper),
        "outlier_count": int(((target < lower) | (target > upper)).sum()),
        "solubility_ranges": {
            "y >= 0": int((target >= 0).sum()),
            "-2 <= y < 0": int(((target >= -2) & (target < 0)).sum()),
            "-4 <= y < -2": int(((target >= -4) & (target < -2)).sum()),
            "y < -4": int((target < -4).sum()),
        },
    }


def nonempty(values: pd.Series) -> pd.Series:
    return values[values.notna() & values.astype("string").str.strip().ne("")]


def duplicate_summary(data: pd.DataFrame, target: pd.Series) -> tuple[dict, pd.DataFrame]:
    counts = {"identical_rows": int(data.duplicated().sum())}
    for name in ("ID", "SMILES", "InChIKey"):
        key = nonempty(data[name])
        counts[name] = int(key.duplicated().sum())
        if name != "ID":
            distinct = target.loc[key.index].groupby(key).nunique()
            counts[f"conflicting_{name}"] = int((distinct > 1).sum())

    smiles = nonempty(data["SMILES"])
    groups = target.loc[smiles.index].groupby(smiles)
    table = groups.agg(
        count="size", solubility_min="min", solubility_max="max",
        solubility_mean="mean", solubility_std="std",
    )
    table["solubility_range"] = table["solubility_max"] - table["solubility_min"]
    return counts, table.loc[table["count"] > 1]


def reliability_groups(data: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    observations = finite_numeric(data["Ocurrences"])
    sd = finite_numeric(data["SD"])
    records = []
    for group in GROUPS:
        mask = data["Group"].eq(group)
        counts = observations[mask].value_counts().sort_index()
        group_sd = sd[mask & observations.gt(1) & sd.ge(0)]
        records.append({
            "group": group,
            "count": int(mask.sum()),
            "percent": 100 * mask.sum() / len(data),
            "solubility_mean": target[mask].mean(),
            "solubility_median": target[mask].median(),
            "occurrence_distribution": json.dumps({str(n): int(count) for n, count in counts.items()}),
            "sd_singleton_zero_count": int((mask & observations.eq(1) & sd.eq(0)).sum()),
            "sd_negative_count": int((mask & sd.lt(0)).sum()),
            "sd_missing_or_nonfinite_count": int((mask & sd.isna()).sum()),
            "sd_available_count": group_sd.count(),
            "sd_min": group_sd.min(),
            "sd_mean": group_sd.mean(),
            "sd_median": group_sd.median(),
            "sd_max": group_sd.max(),
        })
    return pd.DataFrame.from_records(records).set_index("group")


def correlations(data: pd.DataFrame, target: pd.Series) -> dict[str, pd.DataFrame]:
    features = data.loc[:, list(DESCRIPTOR_COLUMNS)].apply(finite_numeric)
    features["Solubility"] = target
    return {method: features.corr(method=method) for method in ("pearson", "spearman")}
