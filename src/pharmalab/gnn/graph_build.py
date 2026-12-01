import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch_geometric
from rdkit import Chem, rdBase

from ..report_files import publish_report_files
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path, verified_file
from .atom_features import ATOM_CATEGORIES, atom_categories, get_atom_feature_names
from .bond_features import BOND_CATEGORIES, bond_categories, get_bond_feature_names
from .graph_builder import graph_molecule, molecule_to_data
from .graph_store import GraphStore


def feature_schema() -> dict:
    return {
        "schema_version": "1.0", "node_features": get_atom_feature_names(), "edge_features": get_bond_feature_names(),
        "atom_categories": {key: list(options) for key, options in ATOM_CATEGORIES.items()},
        "bond_categories": {key: list(options) for key, options in BOND_CATEGORIES.items()},
        "divisors": {"atomic_number": 118, "formal_charge": 4, "isotope": 300, "mass": 200, "radical_electrons": 4},
        "stereochemistry": "RDKit CIP", "edge_indices": "local", "directed_edges_per_bond": 2,
        "self_loops": False,
    }


def _distribution(values):
    return {"min": int(values.min()), "mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)), "max": int(values.max())}


def _write_reports(directory, store, fragments, categories):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nodes = np.diff(store.node_ptr)
    directed = np.diff(store.edge_ptr)
    bonds = directed // 2
    stats = {"graphs": len(nodes), "nodes": _distribution(nodes), "directed_edges": _distribution(directed),
             "bonds": _distribution(bonds), "total_nodes": int(nodes.sum()), "total_bonds": int(bonds.sum()),
             "total_directed_edges": int(directed.sum()), "mean_node_degree": float(directed.sum() / nodes.sum()),
             "edgeless_graphs": int((bonds == 0).sum()), "edgeless_fraction": float((bonds == 0).mean()),
             "multicomponent_graphs": int((np.asarray(fragments) > 1).sum())}
    (directory / "graph_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    unknown = []
    for unit, names, filename, total in (("atom", ATOM_CATEGORIES, "atom_type_frequency.csv", nodes.sum()),
                                         ("bond", BOND_CATEGORIES, "bond_type_frequency.csv", bonds.sum())):
        frequencies = []
        for name, options in names.items():
            counts = categories[unit][name]
            other = {value: n for value, n in counts.items() if value not in options}
            unknown.extend({"unit": unit, "feature": name, "raw_value": value, "count": n}
                           for value, n in sorted(other.items(), key=lambda pair: str(pair[0])))
            for choice in options:
                count = counts[choice] + (sum(other.values()) if choice == "OTHER" else 0)
                frequencies.append({"feature": name, "category": choice, "count": count,
                                    "fraction": count / total if total else 0.0})
        if unit == "atom":
            binary, names, matrix = ("aromatic", "ring"), get_atom_feature_names(), store.node_features.numpy()
        else:
            binary, names, matrix = ("conjugated", "ring"), get_bond_feature_names(), store.edge_features.numpy()
        for field in binary:
            active = int(np.count_nonzero(matrix[:, names.index(field)]))
            if unit == "bond":
                active //= 2
            for flag, count in ((False, total - active), (True, active)):
                frequencies.append({"feature": field, "category": flag, "count": count,
                                    "fraction": count / total if total else 0.0})
        pd.DataFrame(frequencies).to_csv(directory / filename, index=False)
    pd.DataFrame(unknown, columns=["unit", "feature", "raw_value", "count"]).to_csv(directory / "unknown_categories.csv", index=False)
    for values, label, name in ((nodes, "Атомов в графе", "nodes"), (directed, "Направленных рёбер в графе", "edges")):
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.hist(values, bins=min(50, max(1, int(np.ptp(values)) + 1)), color="#285f76")
        ax.set(xlabel=label, ylabel="Количество молекул")
        fig.savefig(directory / f"{name}_histogram.png", dpi=150)
        plt.close(fig)
    (directory / "conclusions.md").write_text(
        f"# Молекулярные графы AqSolDB\n\nОбработаны все {len(nodes)} очищенных структур. "
        f"На одну структуру приходится от {nodes.min()} до {nodes.max()} атомов, медиана {np.median(nodes):g}. "
        f"Средняя степень атома {stats['mean_node_degree']:.3f}.\n\n"
        f"В {stats['edgeless_graphs']} графах отсутствуют связи. Сохранены все изолированные вершины и все "
        f"{stats['multicomponent_graphs']} многокомпонентных структур. Направления одной химической связи "
        "имеют одинаковые признаки. В частотах связей каждая химическая связь учтена один раз.\n\n"
        f"Значения вне словарей встретились {sum(r['count'] for r in unknown)} раз. "
        "Исходные значения и частоты приведены в `unknown_categories.csv`. Отсутствие CIP-метки включает случаи "
        "с неуказанной конфигурацией. Целевые значения в графовом архиве отсутствуют.\n", encoding="utf-8")
    return stats


def build_graph_dataset(root: Path = PROJECT_ROOT) -> dict:
    processed = root / "data/processed"
    report = root / "reports/gnn/dataset"
    report.mkdir(parents=True, exist_ok=True)
    config = root / "configs/graph_features.json"
    if json.loads(config.read_bytes()) != feature_schema():
        raise ValueError("Графовый код расходится с зафиксированной схемой признаков")
    cleaning = json.loads((processed / "cleaning_manifest.json").read_bytes())
    checksum = cleaning["output_sha256"]["clean_dataset.csv"]
    with verified_file(processed / "clean_dataset.csv", checksum) as stream:
        clean = pd.read_csv(stream, usecols=["row_id", "canonical_smiles"])
    if len(clean) != cleaning["kept_rows"] or clean.row_id.duplicated().any():
        raise ValueError("Число или состав row_id расходится с манифестом этапа очистки")
    graphs, fragments = [], []
    categories = {"atom": {name: Counter() for name in ATOM_CATEGORIES},
                  "bond": {name: Counter() for name in BOND_CATEGORIES}}
    for row in clean.itertuples(index=False):
        try:
            mol = graph_molecule(row.canonical_smiles)
            graphs.append(molecule_to_data(mol))
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"Ошибка графа для row_id={row.row_id}: {error}") from error
        fragments.append(len(Chem.GetMolFrags(mol)))
        for group, objects, values in (("atom", mol.GetAtoms(), atom_categories), ("bond", mol.GetBonds(), bond_categories)):
            for obj in objects:
                for name, value in values(obj).items():
                    categories[group][name][value] += 1
    store = GraphStore.from_graphs(clean.row_id.to_numpy(), graphs)
    with TemporaryDirectory(dir=processed) as work, TemporaryDirectory(dir=report) as report_work:
        output = Path(work) / "build"
        output.mkdir()
        report_draft = Path(report_work) / "build"
        report_draft.mkdir()
        store.save(output / "graphs.npz")
        stats = _write_reports(report_draft, store, fragments, categories)
        manifest = {"graph_schema_version": "1.0", "graph_count": stats["graphs"], "failed_graphs": 0,
                    "node_feature_dim": 52, "edge_feature_dim": 14, "total_nodes": stats["total_nodes"],
                    "total_directed_edges": stats["total_directed_edges"], "dataset_sha256": checksum,
                    "graph_features_sha256": sha256_path(config), "graphs_sha256": sha256_path(output / "graphs.npz"),
                    "rdkit_version": rdBase.rdkitVersion, "pytorch_version": str(torch.__version__),
                    "pyg_version": torch_geometric.__version__}
        (output / "graph_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        publish_report_files(report_draft, report)
        publish_report_files(output, processed)
    return manifest
