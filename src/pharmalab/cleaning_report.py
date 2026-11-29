import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from rdkit import Chem

from .cleaning import validate_target
from .eda.figures import BLUE, LOGS, figure
from .eda.statistics import GROUPS, finite_numeric
from .features import source_row_ids
from .molecules import parse_smiles


def measured_target(value: object) -> float:
    try:
        return validate_target(value)
    except ValueError:
        return np.nan


def numeric_summary(values: pd.Series) -> dict:
    observed = finite_numeric(values).dropna()
    measures = observed.agg(["mean", "median", "std", "min", "max"])
    measures["q25"] = observed.quantile(0.25)
    measures["q75"] = observed.quantile(0.75)
    return {
        "count": len(observed),
        **{key: float(value) if pd.notna(value) else None for key, value in measures.items()},
    }


def raw_composition(smiles: pd.Series) -> pd.DataFrame:
    rows = []
    for value in smiles:
        try:
            mol = parse_smiles(value)
        except ValueError:
            rows.append((None, None, None))
        else:
            rows.append((
                Chem.GetFormalCharge(mol),
                any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()),
                len(Chem.GetMolFrags(mol)),
            ))
    return pd.DataFrame(rows, columns=["formal_charge", "has_charged_atoms", "num_fragments"],
                        index=smiles.index)


def population_summary(data: pd.DataFrame) -> dict:
    repeats = finite_numeric(data["Occurrences"])
    sd = finite_numeric(data["SD"])
    valid_sd = sd[repeats.gt(1) & sd.ge(0)]
    known = data.dropna(subset=["formal_charge", "has_charged_atoms", "num_fragments"])
    composition = {
        "net_charged": int(known["formal_charge"].ne(0).sum()),
        "net_neutral": int(known["formal_charge"].eq(0).sum()),
        "charged_atoms": int(known["has_charged_atoms"].sum()),
        "multicomponent": int(known["num_fragments"].gt(1).sum()),
    }
    return {
        "rows": len(data),
        "solubility": numeric_summary(data["Solubility"]),
        "mol_wt": numeric_summary(data["MolWt"]),
        "sd_repeats": numeric_summary(valid_sd),
        "sd_unavailable_count": len(data) - len(valid_sd),
        "sd_singleton_zero_count": int((repeats.eq(1) & sd.eq(0)).sum()),
        "occurrence_counts": {str(int(n)): int(count) for n, count in
                              repeats.dropna().value_counts().sort_index().items()},
        "reliability_groups": data["Group"].value_counts().reindex(GROUPS, fill_value=0).to_dict(),
        "composition": {
            "known": len(known),
            "unknown": len(data) - len(known),
            **{key: {"count": count, "fraction": count / len(known) if len(known) else None}
               for key, count in composition.items()},
        },
    }


def distribution_distance(before: pd.Series, after: pd.Series) -> float | None:
    x, y = (np.sort(finite_numeric(s).dropna().to_numpy()) for s in (before, after))
    if not x.size or not y.size:
        return None
    points = np.union1d(x, y)
    raw_cdf = np.searchsorted(x, points, side="right") / len(x)
    clean_cdf = np.searchsorted(y, points, side="right") / len(y)
    return float(np.max(np.abs(raw_cdf - clean_cdf)))


def plot_distributions(directory: Path, before: pd.DataFrame, after: pd.DataFrame) -> None:
    populations = (("До очистки", before, BLUE), ("После очистки", after, "#ad4d1d"))
    for field, path, title, xlabel in (
        ("Solubility", "target_distribution.png", "Распределение водной растворимости", LOGS),
        ("MolWt", "molecular_weight_distribution.png", "Распределение молярной массы", "Молярная масса, г/моль"),
    ):
        with figure(directory / path, title, xlabel, "Накопленная доля наблюдений") as ax:
            for (label, frame, color), style in zip(populations, ("-", "--"), strict=True):
                values = finite_numeric(frame[field]).dropna()
                if len(values):
                    ax.ecdf(values, color=color, linestyle=style, label=f"{label} (n = {len(values)})")
            if ax.lines:
                ax.legend()
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=0.25)

    with figure(directory / "reliability_groups.png", "Состав выборки по группам AqSolDB",
                "Группа достоверности", "Доля всех записей") as ax:
        x = np.arange(len(GROUPS))
        for (label, frame, color), offset in zip(populations, (-0.2, 0.2), strict=True):
            counts = frame["Group"].value_counts().reindex(GROUPS, fill_value=0)
            ax.bar(x + offset, counts / len(frame) if len(frame) else counts, 0.4, color=color, label=label)
        ax.set_xticks(x, GROUPS)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()


def conclusions(summary: dict) -> str:
    before, after = summary["raw"], summary["clean"]
    lines = [
        "# Результат очистки AqSolDB",
        "",
        f"Исходных записей — {summary['input_rows']}, сохранено — {summary['kept_rows']}, "
        f"исключено — {summary['excluded_rows']}, помещено в карантин — {summary['quarantined_rows']}.",
        "",
        "| Показатель | До очистки | После очистки |",
        "| --- | ---: | ---: |",
    ]
    for label, column, stat in (
        ("Среднее LogS", "solubility", "mean"), ("Медиана LogS", "solubility", "median"),
        ("Стандартное отклонение LogS", "solubility", "std"),
        ("Средняя молярная масса, г/моль", "mol_wt", "mean"),
        ("Медиана SD повторных измерений, LogS", "sd_repeats", "median"),
    ):
        a, b = (p[column][stat] for p in (before, after))
        values = ["—" if v is None else f"{v:.4f}" for v in (a, b)]
        lines.append(f"| {label} | {' | '.join(values)} |")
    for label, key in (
        ("Ненулевой суммарный заряд", "net_charged"),
        ("Есть атом с формальным зарядом", "charged_atoms"),
        ("Несколько фрагментов", "multicomponent"),
    ):
        values = [p["composition"][key]["fraction"] for p in (before, after)]
        formatted = ["—" if v is None else f"{v:.3%}" for v in values]
        lines.append(f"| {label} | {' | '.join(formatted)} |")
    lines.extend([
        "",
        "Молярные массы для обеих выборок взяты из одного столбца MolWt оригинального AqSolDB "
        "с привязкой по row_id. В знаменатель структурных долей вошли строки с распознанным "
        f"графом ({before['composition']['known']} до очистки и {after['composition']['known']} после). "
        f"Для {before['composition']['unknown']} исходных строк состав графа неизвестен.",
        "",
    ])
    for key, label in (("Solubility", "LogS"), ("MolWt", "молярной массы")):
        distance = summary["max_ecdf_distance"][key]
        if distance is not None:
            lines.append(f"При любом пороге {label} накопленная доля записей изменилась "
                         f"максимум на {100 * distance:.4f} процентного пункта.")
    lines.extend([
        "",
        "В G1 доступно одно различающееся наблюдение. Для каждой записи в G2 и G3 их два, "
        "в G4 и G5 — три и более. В G2 и G4 SD выше 0,5 LogS, в G3 и G5 — до 0,5 включительно. "
        "[Методика AqSolDB](https://www.nature.com/articles/s41597-019-0151-1)",
        "",
        f"Исходных записей с одним наблюдением и нулём в поле SD — {before['sd_singleton_zero_count']}. "
        f"Для оценки разброса доступны {before['sd_repeats']['count']} исходных записей с повторами "
        f"и {after['sd_repeats']['count']} сохранённых.",
        "",
    ])
    quarantine = summary["quarantine"]
    if quarantine["rows"]:
        groups = ", ".join(f"{g} — {n}" for g, n in quarantine["reliability_groups"].items() if n)
        lines.append(f"Из основной выборки исключены все измерения конфликтующих структур. "
                     f"В карантине {quarantine['rows']} записей ({groups}). "
                     "Исключение целых групп измерений может снизить представленность веществ "
                     "с высоким межэкспериментальным разбросом. Их исходные значения и диапазоны "
                     "сохранены в журнале исключений и таблице дубликатов.")
    else:
        lines.append("Конфликтующих групп дубликатов не обнаружено. Помещение в карантин "
                     "по расхождению LogS не изменило состав этой выборки.")
    return "\n".join(lines) + "\n"


def write_cleaning_report(
    raw: pd.DataFrame, clean: pd.DataFrame, excluded: pd.DataFrame,
    duplicate_groups: pd.DataFrame, directory: Path,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    before = raw.set_index(source_row_ids(raw)).rename(columns={"Ocurrences": "Occurrences"})
    before["Solubility"] = before["Solubility"].map(measured_target)
    before["MolWt"] = before.get("MolWt", np.nan)
    before = before.join(raw_composition(before["SMILES"]))
    after = clean.set_index("row_id").join(before["MolWt"])
    quarantined = excluded.loc[excluded["status"].eq("QUARANTINED"), "row_id"]
    technical_count = int(excluded["status"].eq("EXCLUDED").sum())
    if len(before) != len(after) + technical_count + len(quarantined):
        raise ValueError("Число исходных записей расходится с суммой итогов очистки")

    summary = {
        "input_rows": len(before),
        "kept_rows": len(after),
        "excluded_rows": technical_count,
        "quarantined_rows": len(quarantined),
        "retained_fraction": len(after) / len(before) if len(before) else None,
        "row_balance_ok": True,
        "raw": population_summary(before),
        "clean": population_summary(after),
        "quarantine": population_summary(before.loc[quarantined]),
        "max_ecdf_distance": {key: distribution_distance(before[key], after[key]) for key in ("Solubility", "MolWt")},
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    reasons = excluded.groupby(["status", "stage", "reason_code"]).size()
    reasons.to_csv(directory / "exclusion_reasons.csv", header=["count"])
    duplicates = duplicate_groups.groupby("decision")["count"].agg(groups="size", rows="sum")
    duplicates.reindex(["KEEP_REPRESENTATIVE", "QUARANTINE"], fill_value=0).to_csv(directory / "duplicate_statistics.csv")
    plot_distributions(directory, before, after)
    (directory / "conclusions.md").write_text(conclusions(summary), encoding="utf-8")
