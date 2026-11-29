import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .eda.figures import LOGS, figure
from .features import FEATURE_NAMES
from .fingerprints import MORGAN_CONFIG
from .split import METHODS, SPLIT_NAMES
from .split_audit import (
    _bit_vectors,
    audit_assignments,
    calculate_nearest_neighbor_similarity,
    check_parent_metadata,
    require_isolation,
)


PROTOCOL_NAMES = {"hybrid_scaffold": "Hybrid Scaffold", "parent_grouped_random": "Group-aware Random"}
SPLIT_LABELS = {"train": "Train", "validation": "Validation", "test": "Test"}
COLORS = {"train": "#286486", "validation": "#d06724", "test": "#68793e"}
DESCRIPTORS = {"MolWt": "Молярная масса, г/моль", "MolLogP": "Расчётный LogP", "TPSA": "TPSA, Å²"}


def _counts(values: pd.Series) -> pd.Series:
    return values.dropna().loc[lambda s: s.ne("")].value_counts()


def _parent_counts(data: pd.DataFrame) -> dict:
    known = data[data["parent_status"].eq("completed")]
    return {
        "completed_parent_rows": len(known),
        "unresolved_parent_rows": len(data) - len(known),
        "unique_parents": known["grouping_parent"].nunique(),
        "acyclic_parent_rows": int(known["parent_is_acyclic"].sum()),
        "acyclic_parent_fraction_of_completed": float(known["parent_is_acyclic"].mean()) if len(known) else None,
    }


def _group_report(directory: Path, metadata: pd.DataFrame) -> dict:
    sizes = metadata.groupby("structural_group_id").size().rename("rows").reset_index()
    sizes = sizes.sort_values(["rows", "structural_group_id"], ascending=[False, True])
    sizes.to_csv(directory / "group_sizes.csv", index=False)
    frequency = _counts(metadata["murcko_scaffold"]).rename("rows").rename_axis("murcko_scaffold").reset_index()
    frequency.sort_values(["rows", "murcko_scaffold"], ascending=[False, True]).to_csv(
        directory / "scaffold_frequency.csv", index=False
    )
    largest = metadata[metadata["structural_group_id"].eq(sizes.iloc[0]["structural_group_id"])]
    raw_scaffolds, parent_scaffolds = (_counts(largest[name]) for name in ("murcko_scaffold", "parent_scaffold"))
    parent_counts = _counts(largest["grouping_parent"])
    pair_keys = largest[["murcko_scaffold", "parent_scaffold"]].fillna("")
    crossings = pair_keys[pair_keys.ne("").all(axis=1) & pair_keys["murcko_scaffold"].ne(pair_keys["parent_scaffold"])]
    primary_raw = str(raw_scaffolds.index[0]) if len(raw_scaffolds) else ""
    primary_parent = str(parent_scaffolds.index[0]) if len(parent_scaffolds) else ""
    connected_by_scaffolds = pd.Series(False, index=largest.index)
    if primary_raw:
        connected_by_scaffolds |= largest["murcko_scaffold"].eq(primary_raw)
    if primary_parent and (largest["murcko_scaffold"].eq(primary_raw)
                           & largest["parent_scaffold"].eq(primary_parent)).any():
        connected_by_scaffolds |= largest["parent_scaffold"].eq(primary_parent)
    group_info = {
        "total_molecules": len(metadata),
        "unique_scaffolds": len(frequency),
        "acyclic_molecules": int(metadata["is_acyclic"].sum()),
        "acyclic_fraction": float(metadata["is_acyclic"].mean()),
        **_parent_counts(metadata),
        "structural_groups": len(sizes),
        "singleton_groups": int(sizes["rows"].eq(1).sum()),
        "largest_group": len(largest),
        "largest_group_fraction": len(largest) / len(metadata),
        "mean_group_size": float(sizes["rows"].mean()),
        "median_group_size": float(sizes["rows"].median()),
        "largest_group_details": {
            "structural_group_id": int(sizes.iloc[0]["structural_group_id"]),
            "unique_parents": len(parent_counts),
            "parents_with_multiple_forms": int(parent_counts.gt(1).sum()),
            "acyclic_parents": largest.loc[largest["parent_is_acyclic"], "grouping_parent"].nunique(),
            "unique_scaffolds": len(raw_scaffolds),
            "unique_parent_scaffolds": len(parent_scaffolds),
            "most_frequent_scaffold": primary_raw,
            "most_frequent_scaffold_rows": int(raw_scaffolds.max()) if len(raw_scaffolds) else 0,
            "most_frequent_parent_scaffold": primary_parent,
            "most_frequent_parent_scaffold_rows": int(parent_scaffolds.max()) if len(parent_scaffolds) else 0,
            "rows_linked_by_dominant_scaffolds": int(connected_by_scaffolds.sum()),
            "rows_with_distinct_nonempty_raw_and_parent_scaffolds": len(crossings),
        },
    }
    (directory / "group_statistics.json").write_text(json.dumps(group_info, indent=2) + "\n", encoding="utf-8")
    with figure(directory / "group_sizes_histogram.png", "Размер структурных групп",
                "Молекул в группе", "Число групп") as ax:
        bins = np.arange(int(np.ceil(np.log2(len(largest) + 1))) + 1)
        ax.hist(sizes["rows"], bins=2 ** bins, color=COLORS["train"], edgecolor="white")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
    return group_info


def _similarities(subsets: dict, fingerprints: pd.Series) -> pd.DataFrame:
    vectors = {name: fingerprints.loc[ids].tolist() for name, ids in subsets.items()}
    frames = []
    for name in ("validation", "test"):
        scores = calculate_nearest_neighbor_similarity(vectors[name], vectors["train"])
        frames.append(pd.DataFrame({"row_id": subsets[name], "split": name, "reference": "train",
                                    "max_similarity": scores}))
        if name == "test":
            against_validation = calculate_nearest_neighbor_similarity(vectors[name], vectors["validation"])
            frames.append(pd.DataFrame({"row_id": subsets[name], "split": name, "reference": "train_validation",
                                        "max_similarity": np.maximum(scores, against_validation)}))
    return pd.concat(frames, ignore_index=True)


def _similarity_stats(scores: pd.Series) -> dict:
    quantiles = scores.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).tolist()
    return {
        "mean": float(scores.mean()), **dict(zip(("q05", "q25", "median", "q75", "q95"), quantiles, strict=True)),
        "max": float(scores.max()),
        "ge_080": int(scores.ge(0.8).sum()), "ge_080_fraction": float(scores.ge(0.8).mean()),
        "ge_090": int(scores.ge(0.9).sum()), "ge_090_fraction": float(scores.ge(0.9).mean()),
        "equal_one": int(scores.eq(1).sum()),
    }


def _summarize_partitions(method: str, rows: pd.DataFrame, neighbors: pd.DataFrame) -> list[dict]:
    stats = []
    for name in SPLIT_NAMES:
        part = rows[rows["split"].eq(name)]
        row = {
            "method": method, "split": name, "rows": len(part), "fraction": len(part) / len(rows),
            "structural_groups": part["structural_group_id"].nunique(),
            "parent_groups": part["parent_group_id"].nunique(),
            "unique_scaffolds": len(_counts(part["murcko_scaffold"])),
            "acyclic_fraction": float(part["is_acyclic"].mean()),
            **_parent_counts(part),
        }
        for column in DESCRIPTORS:
            for stat, value in part[column].agg(["min", "median", "mean", "max"]).items():
                row[f"{column}_{stat}"] = value
        for ref, values in neighbors[neighbors["split"].eq(name)].groupby("reference"):
            row.update({f"nn_{ref}_{stat}": value for stat, value in _similarity_stats(values["max_similarity"]).items()})
        stats.append(row)
    return stats


def _figures(directory: Path, partitions: dict, neighbors: pd.DataFrame, dev_targets: pd.DataFrame) -> None:
    similarity_plot = Figure(figsize=(12, 5), dpi=150, layout="constrained")
    edges = np.linspace(0, 1, 31)
    for ax, method in zip(similarity_plot.subplots(1, 2, sharex=True, sharey=True), METHODS, strict=True):
        data = neighbors[neighbors["method"].eq(method)]
        for (name, reference), values in data.groupby(["split", "reference"], sort=False):
            title = "Train" if reference == "train" else "Train + Validation"
            label = f"{SPLIT_LABELS[name]} → {title}"
            color = COLORS[name] if reference == "train" else "#875a91"
            ax.hist(values["max_similarity"], bins=edges, weights=np.full(len(values), 1 / len(values)),
                    histtype="step", linewidth=1.7, color=color, label=label)
        ax.set(title=PROTOCOL_NAMES[method], xlabel="Максимум Танимото", ylabel="Доля молекул")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
    similarity_plot.savefig(directory / "similarity_histogram.png")

    desc_plot = Figure(figsize=(15, 8), dpi=150, layout="constrained")
    grid = desc_plot.subplots(2, 3, sharex="col", sharey=True)
    for axes, method in zip(grid, METHODS, strict=True):
        for ax, (key, label) in zip(axes, DESCRIPTORS.items(), strict=True):
            for name, subset in partitions[method].groupby("split"):
                ax.ecdf(subset[key], color=COLORS[name], label=SPLIT_LABELS[name])
            ax.set(xlabel=label, title=PROTOCOL_NAMES[method], ylabel="Накопленная доля")
            if key == "MolWt" and partitions[method][key].gt(0).all():
                ax.set_xscale("log")
            elif key == "TPSA":
                ax.set_xscale("asinh", linear_width=30)
            elif key == "MolLogP":
                ax.set_xscale("asinh", linear_width=4)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(fontsize=8)
    desc_plot.savefig(directory / "descriptor_distributions.png")

    with figure(directory / "group_distribution.png", "Структурные группы в выборках",
                "Выборка", "Число представленных структурных групп") as ax:
        locations = np.arange(len(SPLIT_NAMES))
        for i, method in enumerate(METHODS):
            counts = partitions[method].groupby("split")["structural_group_id"].nunique().reindex(SPLIT_NAMES)
            bars = ax.bar(locations + (i - 0.5) * 0.37, counts, 0.37, label=PROTOCOL_NAMES[method])
            ax.bar_label(bars, padding=2)
        ax.set_xticks(locations, [SPLIT_LABELS[s] for s in SPLIT_NAMES])
        ax.margins(y=0.12)
        ax.legend()

    with figure(directory / "development_target_distribution.png", "Растворимость в выборках разработки",
                LOGS, "Накопленная доля молекул") as ax:
        for (method, name), values in dev_targets.groupby(["method", "split"], sort=False):
            ax.ecdf(values["Solubility"], color=COLORS[name], linestyle="-" if method == "hybrid_scaffold" else "--",
                    label=f"{PROTOCOL_NAMES[method]} · {SPLIT_LABELS[name]} (n={len(values)})")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=9)


def _conclusions(group_info: dict, audits: dict, stats: pd.DataFrame, evidence: list[dict]) -> str:
    d = group_info["largest_group_details"]
    lines = [
        "# Структурная независимость выборок", "",
        f"Из {group_info['total_molecules']} молекул получено {group_info['structural_groups']} структурных групп. "
        f"Одна молекула входит в каждую из {group_info['singleton_groups']} одиночных групп. "
        f"Крупнейшая группа объединяет {group_info['largest_group']} записей "
        f"({group_info['largest_group_fraction']:.2%}) и {d['unique_parents']} родительских структур.",
    ]
    lines.extend(["", f"Канонический таутомер родительской формы установлен для "
                  f"{group_info['completed_parent_rows']} из {group_info['total_molecules']} записей "
                  f"({group_info['unique_parents']} различных родителей). "
                  f"Ациклический каркас родителя имеют {group_info['acyclic_parent_rows']} записей "
                  f"из {group_info['completed_parent_rows']} с установленной формой."])
    for item in evidence:
        lines.extend([
            "", f"Для {item['id']} (row_id {item['row_id']}) перечисление таутомеров достигло лимита. "
            f"Канонический SMILES и каркас родителя этой записи остаются неизвестными. "
            f"Проверка исходного каркаса, графа тяжёлых атомов родителя и его циклической части "
            f"охватила {item['compared_rows']} других записей ({item['compared_unique_parents']} разных родителей). "
            "Партнёров для объединения по правилам разбиения не найдено. "
            "В обоих протоколах запись образует отдельную группу. В сравнение SMILES, каркасов и "
            "отпечатков установленных родителей входят только записи с установленной родительской формой. "
            "Исходная молекула включена в расчёт ближайших соседей по исходным отпечаткам.",
        ])
    if d["most_frequent_scaffold"]:
        lines.append(f"Исходный каркас `{d['most_frequent_scaffold']}` объединяет "
                     f"{d['most_frequent_scaffold_rows']} записей этой группы. "
                     f"На самый частый родительский каркас `{d['most_frequent_parent_scaffold']}` "
                     f"приходится {d['most_frequent_parent_scaffold_rows']} записей. "
                     f"Связность как минимум {d['rows_linked_by_dominant_scaffolds']} записей "
                     f"объясняется совпадениями этих каркасов. "
                     f"У {d['rows_with_distinct_nonempty_raw_and_parent_scaffolds']} записей исходный "
                     "и родительский непустые каркасы различны.")
    lines += [
        f"Несколько исходных химических форм имеют {d['parents_with_multiple_forms']} родителей этой группы. "
        f"Ациклических родительских структур в группе — {d['acyclic_parents']}.",
        "",
        "| Протокол | Выборка | Молекул | Групп | Каркасов | Ациклических |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in stats.itertuples():
        lines.append(f"| {PROTOCOL_NAMES[row.method]} | {SPLIT_LABELS[row.split]} | {row.rows} | "
                     f"{row.structural_groups} | {row.unique_scaffolds} | {row.acyclic_fraction:.1%} |")
    lines += [
        "",
        "Для каждой пары выборок подсчитаны общие идентификаторы. Сумма по трём парам может учитывать "
        "один каркас несколько раз, если он встречается во всех трёх выборках.",
        "",
    ]
    for method in METHODS:
        audit = audits[method]
        lines.append(f"В разбиении {PROTOCOL_NAMES[method]} общих родительских структур — {audit['parent_overlap']}, "
                     f"непустых исходных каркасов — {audit['scaffold_overlap']}, "
                     f"родительских каркасов — {audit['parent_scaffold_overlap']}, "
                     f"обобщённых каркасов — {audit['generic_scaffold_overlap']}. "
                     f"Межвыборочных пар ациклических родителей на пороге группировки и выше — "
                     f"{audit['acyclic_pair_overlap']}.")
    lines += [
        "", "| Протокол | Запрос | База сравнения | Медиана максимума Танимото | Доля ≥ 0,80 | Равны 1 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in stats.loc[stats["split"].ne("train")].to_dict("records"):
        for ref in (("train", "train_validation") if row["split"] == "test" else ("train",)):
            label = "Train" if ref == "train" else "Train + Validation"
            lines.append(f"| {PROTOCOL_NAMES[row['method']]} | {SPLIT_LABELS[row['split']]} | {label} | "
                         f"{row[f'nn_{ref}_median']:.3f} | {row[f'nn_{ref}_ge_080_fraction']:.2%} | "
                         f"{int(row[f'nn_{ref}_equal_one'])} |")
    test_rows = stats[stats["split"].eq("test")].set_index("method")
    lines += [
        "",
        f"Близкий аналог в Train (Танимото ≥ 0,80) имеется у "
        f"{test_rows.loc['hybrid_scaffold', 'nn_train_ge_080_fraction']:.2%} основного Test "
        f"и у {test_rows.loc['parent_grouped_random', 'nn_train_ge_080_fraction']:.2%} сравнительного Test.",
        "",
        "Hybrid Scaffold объединяет молекулы по родительской форме, непустым каркасам и цепочкам "
        "сходства ациклических родителей. Случайный протокол удерживает вместе химические формы одного "
        "родителя. Разные циклические каркасы могут нести сходные окружения. Одинаковые биты Morgan "
        "возможны и у разных структур. Таблица сходства использует исходные отпечатки с хиральностью. "
        "[Коэффициент Танимото в RDKit](https://www.rdkit.org/docs/source/rdkit.DataStructs.cDataStructs.html)",
        "",
        "График LogS охватывает Train и Validation. Для сравнительного протокола из этих двух наборов "
        "дополнительно исключены строки основного Test. Результаты экспериментов со сравнительным "
        "разбиением рассматриваются после финальной оценки основной модели. Предшествующий общий "
        "аудит AqSolDB ограничивает независимость внутреннего Test. Проверка обобщения на другой "
        "экспериментальный источник требует внешних данных.",
    ]
    return "\n".join(lines) + "\n"


def write_split_report(directory: Path, assignments: dict[str, pd.DataFrame], metadata: pd.DataFrame,
                       arrays: Mapping[str, np.ndarray], threshold: float = 0.8, *,
                       config: dict | None = None) -> dict[str, dict]:
    metadata, evidence = check_parent_metadata(metadata, config)
    audits = {method: audit_assignments(assignments[method], metadata, method, threshold) for method in METHODS}
    for method, audit in audits.items():
        require_isolation(audit, method)
    ids = pd.Index(arrays["row_ids"], name="row_id")
    if (ids.dtype != np.int64 or not ids.is_unique
            or not ids.sort_values().equals(pd.Index(metadata["row_id"]).sort_values())):
        raise ValueError("Номера строк матриц расходятся с метаданными каркасов")
    morgan, descriptors, targets = arrays["X_morgan"], arrays["X_descriptors"], arrays["y"]
    if (morgan.shape != (len(ids), MORGAN_CONFIG["fingerprint_size"]) or morgan.dtype != np.uint8
            or np.any(morgan > 1) or descriptors.shape != (len(ids), len(FEATURE_NAMES))
            or descriptors.dtype != np.float64 or not np.isfinite(descriptors).all()
            or targets.shape != (len(ids),) or targets.dtype != np.float64):
        raise ValueError("Матрицы для отчёта расходятся со схемой признаков")
    fingerprints = pd.Series(_bit_vectors(morgan), index=ids)
    data = metadata.set_index("row_id")[["structural_group_id", "parent_group_id", "murcko_scaffold", "is_acyclic",
                                         "grouping_parent", "parent_status", "parent_is_acyclic"]]
    data = data.join(pd.DataFrame(descriptors, columns=FEATURE_NAMES, index=ids)[list(DESCRIPTORS)])
    primary = assignments["hybrid_scaffold"]
    development_ids = primary.loc[primary["split"].ne("test"), "row_id"]
    targets = pd.Series(targets, index=ids).loc[development_ids]
    if not np.isfinite(targets).all():
        raise ValueError("В выборке разработки обнаружен неконечный LogS")
    partitions, neighbors, dev_targets, stats = {}, [], [], []
    for method in METHODS:
        rows = data.join(assignments[method].set_index("row_id")["split"]).sort_index()
        partitions[method] = rows
        subsets = {name: rows.index[rows["split"].eq(name)] for name in SPLIT_NAMES}
        scores = _similarities(subsets, fingerprints)
        neighbors.append(scores.assign(method=method))
        development = rows.loc[rows["split"].ne("test"), ["split"]].join(targets.rename("Solubility"), how="inner")
        dev_targets.append(development.assign(method=method))
        for row in _summarize_partitions(method, rows, scores):
            if row["split"] != "test":
                logs = development.loc[development["split"].eq(row["split"]), "Solubility"]
                row["development_target_rows"] = len(logs)
                row.update({f"development_LogS_{s}": v for s, v in logs.agg(["min", "mean", "median", "max"]).items()})
            stats.append(row)
    directory.mkdir(parents=True, exist_ok=True)
    group_info = _group_report(directory, metadata)
    (directory / "singleton_evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf-8")
    neighbors = pd.concat(neighbors, ignore_index=True)
    stats = pd.DataFrame(stats)
    neighbors.to_csv(directory / "nearest_neighbor_similarity.csv", index=False)
    stats.to_csv(directory / "split_statistics.csv", index=False)
    pd.concat([pd.DataFrame(audit["pairs"]).assign(method=method) for method, audit in audits.items()]).to_csv(
        directory / "scaffold_overlap.csv", index=False
    )
    _figures(directory, partitions, neighbors, pd.concat(dev_targets, ignore_index=True))
    (directory / "conclusions.md").write_text(_conclusions(group_info, audits, stats, evidence), encoding="utf-8")
    return audits
