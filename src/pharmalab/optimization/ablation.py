import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dl.source import ExperimentSource
from ..eda.figures import figure
from .feature_selection import FEATURES, MolecularFeatureSelector
from .prediction_data import publish_directory
from .research import evaluate_fit, finalists, with_runtime


DESCRIPTOR_GROUPS = {
    "size": ("MolWt", "MolMR", "HeavyAtomCount", "NumValenceElectrons", "LabuteASA"),
    "lipophilicity": ("MolLogP",),
    "polarity": ("TPSA", "NumHDonors", "NumHAcceptors", "NumHeteroatoms"),
    "flexibility": ("NumRotatableBonds",),
    "topology": ("RingCount", "NumAromaticRings", "NumAliphaticRings", "NumSaturatedRings", "BalabanJ", "BertzCT"),
}


def build_ablation_configs() -> list[dict]:
    cases = [{"name": feature, "feature_set": feature} for feature in FEATURES]
    cases.extend({"name": f"without_{group}", "feature_set": "combined", "exclude": names}
                 for group, names in DESCRIPTOR_GROUPS.items())
    cases.extend({"name": policy, "feature_set": "combined", "policy": policy} for policy in ("F1", "F2"))
    return cases


def ablation_mask(X_train, case, *, correlation_threshold=.95, min_fingerprint_occurrences=5):
    feature_set = case["feature_set"]
    policy = case.get("policy", "F0")
    selector = MolecularFeatureSelector(feature_set, remove_constant=policy != "F0",
                                        correlation_threshold=correlation_threshold if policy == "F2" else None,
                                        min_fingerprint_occurrences=min_fingerprint_occurrences if policy == "F2" else 1)
    selector.fit(X_train)
    names = np.asarray(FEATURES[feature_set])
    mask = selector.get_support()
    removed = dict(selector.removed_features_)
    for name in case.get("exclude", ()):
        mask[names == name] = False
        removed[name] = "ablation"
    return mask, names[mask], removed


def run_ablation(model_config: dict, ablation_configs: list[dict], cv_folds: list, *, source=None, policy=None,
                 seed=42) -> pd.DataFrame:
    source = ExperimentSource() if source is None else source
    policy = {} if policy is None else policy
    records, removed_features = [], []
    matrices = {f: source.training_arrays(f) for f in {c["feature_set"] for c in ablation_configs}}
    for case in ablation_configs:
        feature_set = case["feature_set"]
        x, y, ids = matrices[feature_set]
        for fold, (train, hold) in enumerate(cv_folds):
            X_train = x[train]
            mask, columns, removed = ablation_mask(X_train, case, **policy)
            meta = {"model_name": model_config["model_name"], "ablation": case["name"], "fold": fold}
            removed_features.extend({**meta, "feature": name, "reason": reason} for name, reason in removed.items())
            metrics = evaluate_fit(model_config, feature_set, columns, (X_train[:, mask], y[train], ids[train]),
                                   (x[hold][:, mask], y[hold], ids[hold]), seed, early_stopping=True)
            records.append({**meta, "feature_set": feature_set, "feature_count": int(mask.sum()),
                            "training_rows": len(train), "holdout_rows": len(hold), "seed": seed, **metrics})
    result = pd.DataFrame(records)
    result.attrs["removed_features"] = removed_features
    return result


def run_ablation_stage(config, artifacts, reports):
    with publish_directory(Path(reports) / "ablation") as draft:
        return _write_ablation(config, artifacts, reports, draft)


def _write_ablation(config, artifacts, reports, directory):
    candidates = finalists(artifacts, reports, families=True)
    cases = build_ablation_configs()
    source = ExperimentSource()
    frames, removed = [], []
    for candidate in candidates:
        table = with_runtime(candidate, _ablate_candidate, cases, source.folds, config)
        removed.extend(table.attrs.pop("removed_features"))
        frames.append(table)
    results = pd.concat(frames, ignore_index=True)
    results.to_csv(directory / "results.csv", index=False)
    pd.DataFrame(removed, columns=["model_name", "ablation", "fold", "feature", "reason"]).to_csv(
        directory / "removed_features.csv", index=False)
    (directory / "feature_groups.json").write_text(json.dumps(DESCRIPTOR_GROUPS, indent=2) + "\n")
    ordered = [case["name"] for case in cases]
    summary = results.pivot_table(index="ablation", columns="model_name", values="mae").loc[ordered]
    with figure(directory / "ablation_comparison.png", "Вклад групп признаков", "Средняя MAE контрольных фолдов, LogS",
                "Набор признаков", (10, 7)) as ax:
        summary.plot.barh(ax=ax)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    lines = ["# Вклад групп признаков", "",
             "Каждая конфигурация заново обучена на трёх фиксированных структурных фолдах. "
             "Положительная разница MAE с Combined означает ухудшение после изменения состава признаков.", "",
             "| Модель | Эксперимент | Средняя MAE | Разница с Combined |",
             "| --- | --- | ---: | ---: |"]
    notes = []
    for model, scores in summary.items():
        for name, score in scores.items():
            lines.append(f"| {model} | {name} | {score:.4f} | {score - scores['combined']:+.4f} |")
        changes = scores[[n for n in ordered if n.startswith("without_")]] - scores["combined"]
        notes.append(f"Для {model} наибольшее изменение ошибки при исключении группы по модулю наблюдалось "
                     f"у {changes.abs().idxmax().removeprefix('without_')} ({changes.loc[changes.abs().idxmax()]:+.4f} LogS).")
    lines += ["", "\n\n".join(notes)]
    (directory / "conclusions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


def _ablate_candidate(candidate, cases, folds, config):
    return run_ablation(candidate, cases, folds, policy=config["feature_selection"], seed=config["search"]["seed"])
