import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, rdFingerprintGenerator
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import permutation_importance

from ..dl.source import ExperimentSource
from ..features import FEATURE_NAMES
from ..fingerprints import _GENERATOR
from ..ml.metrics import mae
from ..molecules import parse_smiles
from .feature_selection import FEATURES
from .prediction_data import publish_directory
from .research import finalists, load_predictor, validation_arrays, with_runtime


class _ProjectedRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, model, columns):
        self.model = model
        self.columns = columns

    def fit(self, X, y=None):
        self.reference_ = np.asarray(X)
        return self

    def predict(self, X):
        if len(X) != len(self.reference_):
            raise ValueError("Нужен тот же набор строк, что и для перестановок")
        if np.array_equal(self.columns, np.arange(self.reference_.shape[1])):
            return self.model.predict(X)
        full = self.reference_.copy()
        full[:, self.columns] = X
        return self.model.predict(full)


def calculate_permutation_importance(model, X: np.ndarray, y: np.ndarray, feature_names: list[str],
                                     n_repeats: int = 10, seed: int = 42, *, columns=None) -> pd.DataFrame:
    X, y = np.asarray(X), np.asarray(y)
    if len(feature_names) != X.shape[1] or n_repeats < 1:
        raise ValueError("Проверьте число признаков и число перестановок")
    cols = np.arange(X.shape[1]) if columns is None else np.asarray(columns)
    if (not len(cols) or len(np.unique(cols)) != len(cols) or cols.min() < 0 or cols.max() >= X.shape[1]):
        raise ValueError("Некорректный список столбцов для перестановок")
    estimator = _ProjectedRegressor(model, cols).fit(X)
    scores = permutation_importance(estimator, X[:, cols], y, scoring="neg_mean_absolute_error", n_repeats=n_repeats,
                                    random_state=seed, n_jobs=1)
    return pd.DataFrame({"feature": np.asarray(feature_names)[cols], "importance_mean": scores.importances_mean,
                         "importance_std": scores.importances_std, "baseline_mae": mae(y, model.predict(X)),
                         "permutation_repeats": n_repeats})


def group_permutation_importance(model, X, y, groups, repeats=10, seed=42):
    X = np.asarray(X)
    if repeats < 1 or not groups:
        raise ValueError("Нужны группы признаков и хотя бы одна перестановка")
    baseline = mae(y, model.predict(X))
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(X)) for _ in range(repeats)]
    rows = []
    for name, columns in groups.items():
        values = []
        for order in orders:
            permuted = X.copy()
            permuted[:, columns] = X[order][:, columns]
            values.append(mae(y, model.predict(permuted)) - baseline)
        rows.append({"feature": name, "importance_mean": np.mean(values), "importance_std": np.std(values),
                     "baseline_mae": baseline, "permutation_repeats": repeats})
    return pd.DataFrame(rows)


def check_additivity(predictions, explanation, tolerance=.001):
    actual = np.asarray(predictions, dtype=np.float64)
    contributions = np.asarray(explanation.values, dtype=np.float64)
    if contributions.ndim != 2 or actual.shape != (len(contributions),):
        raise ValueError("Размерности SHAP и прогнозов расходятся")
    reconstructed = np.asarray(explanation.base_values, dtype=np.float64) + contributions.sum(axis=1)
    if reconstructed.shape != actual.shape:
        raise ValueError("Для каждой молекулы требуется одно базовое значение SHAP")
    errors = np.abs(reconstructed - actual)
    if not np.isfinite(errors).all() or errors.max() > tolerance:
        raise ValueError(f"Ошибка аддитивности TreeSHAP {errors.max():.6g} превышает допуск {tolerance}")
    return errors


def explanation_rows(target, predictions, count, seed):
    if min(count, len(target)) < 20:
        raise ValueError("Для локальных объяснений требуется не менее 20 примеров")
    limit = min(count, len(target))
    rng = np.random.default_rng(seed)
    global_rows = rng.choice(len(target), size=limit - 10, replace=False)
    worst = np.argsort(-np.abs(target - predictions), kind="stable")[:10]
    all_rows = np.array(list(dict.fromkeys([*global_rows.tolist(), *worst.tolist()])))
    eligible = np.setdiff1d(global_rows, worst)
    if len(eligible) < 10:
        extra = rng.choice(np.setdiff1d(np.arange(len(target)), all_rows), size=10 - len(eligible), replace=False)
        eligible = np.r_[eligible, extra]
        all_rows = np.r_[all_rows, extra]
    random_rows = rng.choice(eligible, size=10, replace=False)
    return all_rows, global_rows, random_rows, worst


def _save_plot(path, plot, *args, seed, **kwargs):
    original = np.random.get_state()
    try:
        np.random.seed(seed)
        plot(*args, show=False, **kwargs)
        plt.gcf().savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close("all")
        np.random.set_state(original)


def _environment(molecule, center, radius):
    bonds = list(Chem.FindAtomEnvironmentOfRadiusN(molecule, radius, center))
    if not bonds:
        return molecule.GetAtomWithIdx(center).GetSymbol()
    atoms = {center}
    for i in bonds:
        bond = molecule.GetBondWithIdx(i)
        atoms.update([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
    return Chem.MolFragmentToSmiles(molecule, atomsToUse=sorted(atoms), bondsToUse=bonds, isomericSmiles=True)


def fingerprint_environments(bits, source, X, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = source.rows["train"]
    fingerprints = X[:, -len(FEATURES["morgan"]):]
    records = []
    for bit in bits:
        examples, seen = [], set()
        for ix in np.flatnonzero(fingerprints[:, bit]):
            mol = parse_smiles(rows.canonical_smiles.iloc[ix])
            info = rdFingerprintGenerator.AdditionalOutput()
            info.AllocateBitInfoMap()
            _GENERATOR.GetFingerprint(mol, additionalOutput=info)
            mapping = info.GetBitInfoMap()
            if bit not in mapping:
                raise ValueError("Атомные окружения расходятся с исходной строкой Morgan")
            for n, (center, radius) in enumerate(mapping[bit]):
                fragment = _environment(mol, center, radius)
                if fragment in seen and len(examples) >= 1:
                    continue
                seen.add(fragment)
                examples.append((mol, int(bit), mapping, n))
                records.append({"bit": int(bit), "row_id": int(rows.index[ix]), "atom": center, "radius": radius,
                                "fragment": fragment, "canonical_smiles": rows.canonical_smiles.iloc[ix]})
                if len(examples) == 3:
                    break
            if len(examples) == 3:
                break
        if not examples:
            raise ValueError(f"В Train отсутствуют примеры бита {bit}")
        png = Draw.DrawMorganBits(examples, useSVG=False, subImgSize=(260, 220))
        (output / f"bit_{bit}.png").write_bytes(png)
    pd.DataFrame(records).to_csv(output / "environments.csv", index=False)


def _tree_shap(model, source, feature, X, target, ids, names, config, output):
    import shap

    plt.switch_backend("Agg")
    train_x, _, train_ids = source.training_arrays(feature)
    n_background = config["explainability"]["background_samples"]
    seed = config["search"]["seed"]
    bg = np.random.default_rng(seed).choice(len(train_x), min(len(train_x), n_background), replace=False)
    predictions = model.predict(X)
    rows, global_rows, random_rows, worst = explanation_rows(target, predictions,
                                                             config["explainability"]["explanation_samples"], seed)
    positions = {row: i for i, row in enumerate(rows)}
    transform = model[:-1].transform
    background, values = transform(train_x[bg]), transform(X[rows])
    explainer = shap.TreeExplainer(model[-1], data=background, feature_perturbation="interventional", model_output="raw")
    explanations = explainer(values, check_additivity=False)
    explanations.feature_names = list(names)
    deltas = check_additivity(predictions[rows], explanations)
    output.mkdir(parents=True, exist_ok=True)
    for subdir in ("dependence", "waterfall"):
        (output / subdir).mkdir(exist_ok=True)
    global_shap = explanations[[positions[i] for i in global_rows]]
    importance = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(global_shap.values).mean(axis=0)})
    importance = importance.sort_values("mean_abs_shap", ascending=False, kind="stable")
    importance.to_csv(output / "shap_importance.csv", index=False)
    _save_plot(output / "shap_bar.png", shap.plots.bar, global_shap, seed=seed, max_display=15)
    _save_plot(output / "shap_beeswarm.png", shap.plots.beeswarm, global_shap, seed=seed, max_display=15,
               group_remaining_features=False)
    for name in importance.feature.iloc[:3]:
        _save_plot(output / "dependence" / f"{name}.png", shap.plots.scatter, global_shap[:, name], seed=seed)
    local = []
    for group, sample in (("random", random_rows), ("largest_errors", worst)):
        for ix in sample:
            pos = positions[ix]
            local.append({"selection": group, "row_id": ids[ix], "actual_logs": target[ix],
                          "predicted_logs": predictions[ix], "base_value": explanations.base_values[pos],
                          "additivity_error": deltas[pos], "smiles": source.rows["validation"].canonical_smiles.iloc[ix]})
            _save_plot(output / "waterfall" / f"{group}_{ids[ix]}.png", shap.plots.waterfall, explanations[pos], seed=seed)
    pd.DataFrame(local).to_csv(output / "waterfall/local_predictions.csv", index=False)
    info = {"method": "TreeExplainer", "feature_perturbation": "interventional", "model_output": "raw",
            "background_train_ids": train_ids[bg].tolist(), "global_validation_ids": ids[global_rows].tolist(),
            "all_explained_validation_ids": ids[rows].tolist(), "max_additivity_error": float(deltas.max()),
            "test_evaluated": False}
    (output / "explanation_sample.json").write_text(json.dumps(info, indent=2) + "\n")
    top_bits = importance[importance.feature.str.startswith("morgan_")].feature.head(10).tolist()
    if top_bits:
        fingerprint_environments([int(bit.split("_")[1]) for bit in top_bits], source, train_x,
                                 output / "fingerprint_environments")
    return top_bits, info["max_additivity_error"]


def _explain_candidate(candidate, config, output):
    name, feature = candidate["model_name"], candidate["feature_set"]
    model = load_predictor(candidate)
    source = ExperimentSource()
    X, target, ids = validation_arrays(source, feature)
    names = FEATURES[feature]
    columns = {k: i for i, k in enumerate(names)}
    focus = [f for f in FEATURE_NAMES if f in columns]
    additivity = None
    trees = {"extra_trees", "random_forest", "xgboost", "gradient_boosting", "catboost", "lightgbm"}
    if name in trees:
        bits, additivity = _tree_shap(model, source, feature, X, target, ids, names, config, output)
        focus.extend(bits)
    repeats = config["explainability"]["permutation_repeats"]
    seed = config["search"]["seed"]
    individual = calculate_permutation_importance(model, X, target, names, repeats, seed,
                                                  columns=[columns[f] for f in focus]) if focus else pd.DataFrame()
    blocks = {}
    if feature != "morgan":
        blocks["descriptors"] = slice(0, len(FEATURE_NAMES))
    if feature != "descriptors":
        blocks["morgan"] = slice(len(names) - len(FEATURES["morgan"]), len(names))
    group = group_permutation_importance(model, X, target, blocks, repeats, seed)
    return individual.assign(model_name=name, feature_set=feature), group.assign(model_name=name, feature_set=feature), additivity


def run_explainability(config, artifacts, reports):
    with publish_directory(Path(reports) / "explainability") as draft:
        return _write_explanations(config, artifacts, reports, draft)


def _write_explanations(config, artifacts, reports, output):
    all_single, all_groups, notes = [], [], []
    for candidate in finalists(artifacts, reports):
        individual, groups, error = with_runtime(candidate, _explain_candidate, config, output)
        all_single.append(individual)
        all_groups.append(groups)
        if len(individual):
            best = individual.loc[individual.importance_mean.idxmax()]
            notes.append(f"Для {candidate['model_name']} сильнее всего возросла MAE при перестановке "
                         f"{best.feature} ({best.importance_mean:+.4f} LogS).")
        if error is not None:
            notes.append(f"Максимальная ошибка восстановления выхода TreeSHAP составила {error:.2g} LogS. "
                         "В глобальную оценку вошла случайная часть Validation. Худшие прогнозы добавлены "
                         "для локального разбора и исключены из глобальной оценки, если не попали в случайную часть.")
    result = pd.concat(all_single, ignore_index=True)
    groups = pd.concat(all_groups, ignore_index=True)
    result.to_csv(output / "permutation_importance.csv", index=False)
    groups.to_csv(output / "group_importance.csv", index=False)
    note = ["# Интерпретация прогнозов", *notes,
            "Для блочной проверки все признаки одного блока перенесены совместно одной перестановкой строк. "
            "Зависимости внутри блока сохранены. При корреляции между блоками измерение зависит от состава остальных признаков.",
            "Атомные окружения в таблице указаны для молекул Train, в которых RDKit установил соответствующий бит. "
            "При хешировании один и тот же бит может соответствовать нескольким видам окружений."]
    (output / "conclusions.md").write_text("\n\n".join(note) + "\n", encoding="utf-8")
    return result
