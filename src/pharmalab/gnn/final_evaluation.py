import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from ..dl.checkpoints import atomic_path
from ..dl.source import ExperimentSource
from ..features import FEATURE_NAMES
from ..ml.report import nearest_analogues
from ..optimization.applicability import fold_neighbors
from ..optimization.prediction_data import fold_series
from ..optimization.uncertainty import fit_residual_intervals
from ..split_files import sha256_path, verified_file
from .experiment import ARCHITECTURES, write_json, write_table
from .integrity import verify_graph_source


ROLES = {"dummy_median", "esol_refit", "best_classical", "best_mlp", "best_gnn", "hybrid",
         "best_ensemble", "lightweight"}
METRICS = ["rmse", "r2", "median_absolute_error", "mean_bias", "macro_group_mae"]


@contextmanager
def evaluation_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def graph_candidates(root):
    board = pd.read_csv(root / "reports/gnn/leaderboard.csv")
    if set(board.model_name) != {*ARCHITECTURES, "atom_pooling", "hybrid"} or len(board) != 6:
        raise ValueError("Для отбора требуются шесть результатов Validation")
    pure = board[board.model_name.isin(ARCHITECTURES)].sort_values(["validation_mae", "validation_rmse", "cv_mae", "model_id"])
    candidates = []
    for role, row in (("best_gnn", pure.iloc[0]), ("hybrid", board[board.model_name == "hybrid"].iloc[0])):
        folder = Path(row.artifact_path).parent
        metadata = json.loads(project_file(root, str(folder / "metadata.json")).read_bytes())
        cfg = json.loads((root / "configs/gnn.json").read_bytes())
        sig = metadata["signature"]
        if (metadata["training_scope"] != "train_only" or metadata["test_evaluated"] is not False
                or sig["config"] != cfg or sig["fold"] is not None or sig["variant"] != "full"
                or sig["model"]["architecture"] != row.model_name or sig["model"]["depth"] != int(row.depth)):
            raise ValueError(f"Графовый кандидат расходится с основным протоколом: {row.model_id}")
        names = ["model.pt", "model_config.json", "graph_feature_schema.json", "metadata.json",
                 "oof_predictions.csv", "validation_predictions.csv"]
        if role == "hybrid":
            names.append("scaler.joblib")
        candidates.append({"id": row.model_id, "roles": [role], "family": "gnn", "model_dir": str(folder),
                           "oof_path": str(folder / "oof_predictions.csv"),
                           "validation_path": str(folder / "validation_predictions.csv"),
                           "artifact_files": [str(folder / n) for n in names], "cv_mae": float(row.cv_mae),
                           "validation_mae": float(row.validation_mae), "validation_rmse": float(row.validation_rmse),
                           "group_macro_mae": float(row.group_macro_mae),
                           "performance": {k: row[k].item() if isinstance(row[k], np.generic) else row[k]
                                           for k in ("fit_time_seconds", "inference_p95_ms", "smiles_inference_p95_ms",
                                                     "model_size_bytes")}})
    return candidates


def graph_predictions(root, candidate, smiles):
    from ..ml.prediction import predict_solubility

    return predict_solubility(root / candidate["model_dir"], smiles)


def calibrate(root, candidates, source):
    bits, y, ids = source.training_arrays("morgan")
    numbers = fold_series(source).loc[ids].to_numpy()
    neighbors = fold_neighbors(bits, ids, numbers, 1)
    similarities = neighbors.set_index("row_id", verify_integrity=True).loc[ids, "similarity"]
    groups = source.rows["train"].loc[ids, "structural_group_id"]
    params = json.loads((root / "configs/optimization.json").read_bytes())["uncertainty"]
    result = {}
    for c in candidates:
        df = pd.read_csv(root / c["oof_path"], float_precision="round_trip").set_index("row_id", verify_integrity=True)
        if not df.sort_index().index.equals(groups.index):
            raise ValueError(f"Неполный набор OOF для {c['id']}")
        df = df.loc[ids]
        graph = c["family"] == "gnn"
        actual, predicted, fold = ("y_true", "y_pred", "fold") if graph else ("actual_logs", "predicted_logs", "cv_fold")
        if not np.allclose(df[actual], y, rtol=0, atol=1e-12) or not np.array_equal(df[fold], numbers):
            raise ValueError(f"Метки или фолды OOF расходятся с Train для {c['id']}")
        result[c["id"]] = fit_residual_intervals(y, df[predicted], similarities, groups, params["target_coverage"],
                                                  min_bin_samples=params["min_bin_samples"], min_bin_groups=params["min_bin_groups"])
    return result


def _role_index(candidates):
    by_role = {}
    ids = set()
    for c in candidates:
        if c["id"] in ids:
            raise ValueError("Один артефакт повторно включён в финальную оценку")
        ids.add(c["id"])
        for role in c["roles"]:
            if role in by_role:
                raise ValueError(f"Повтор роли {role}")
            by_role[role] = c["id"]
    if by_role.keys() != ROLES:
        raise ValueError("Не представлены все категории финальных кандидатов")
    return by_role


def candidate_order(c):
    return (c["validation_mae"], c["validation_rmse"], c["group_macro_mae"],
            c["performance"]["smiles_inference_p95_ms"], c["performance"]["model_size_bytes"], c["id"])


def validate_protocol(protocol):
    fixed = {"evaluation_version": "1.0", "split_method": "hybrid_scaffold", "training_scope": "train_only",
             "primary_metric": "mae", "secondary_metrics": METRICS,
             "bootstrap_resamples": 2000, "confidence_level": .95, "bootstrap_unit": "structural_group", "seed": 42}
    if (any(protocol.get(k) != v for k, v in fixed.items()) or protocol.get("allow_test_evaluation") is not True
            or protocol.get("allow_hyperparameter_changes") is not False or protocol.get("allow_test_based_selection") is not False):
        raise ValueError("Параметры финальной оценки расходятся с зафиксированным протоколом")
    roles = _role_index(protocol["candidate_artifacts"])
    if protocol["primary_model"] != min(protocol["candidate_artifacts"], key=candidate_order)["id"]:
        raise ValueError("Основная модель расходится с результатом выбора на Validation")
    for a, b in protocol["comparisons"]:
        if a == b or a not in roles.values() or b not in roles.values():
            raise ValueError("Некорректная пара для статистического сравнения")
    if not protocol["comparisons"]:
        raise ValueError("Не заданы парные сравнения")


def project_file(root, name):
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Артефакт должен находиться в проекте")
    return path


def verify_freeze(root, config):
    directory = root / "artifacts/final"
    if not config.is_file() or not (directory / "frozen_candidates.json").is_file():
        raise ValueError("Оценка Test требует предварительной фиксации кандидатов")
    if config.read_bytes() != (directory / "frozen_candidates.json").read_bytes():
        raise ValueError("Конфигурация отличается от замороженного протокола")
    protocol = json.loads(config.read_bytes())
    validate_protocol(protocol)
    for candidate in protocol["candidate_artifacts"]:
        if not candidate["artifact_files"] or set(candidate["artifact_files"]) != candidate["sha256"].keys():
            raise ValueError("Не все файлы модели зафиксированы")
    for hashes in [protocol["inputs_sha256"], *(c["sha256"] for c in protocol["candidate_artifacts"])]:
        for name, digest in hashes.items():
            if sha256_path(project_file(root, name)) != digest:
                raise ValueError(f"Изменилась контрольная сумма {name}")
    return protocol


def publish_freeze(config, manifest, protocol):
    if config.is_file():
        if json.loads(config.read_bytes()) != protocol:
            raise ValueError("Этот файл уже фиксирует другой эксперимент. Опубликованный Test-протокол сохранён")
    else:
        write_json(config, protocol)
    with atomic_path(manifest) as draft:
        draft.write_bytes(config.read_bytes())


def freeze_candidates(root, config):
    from .final_candidates import tabular_candidates, validate_tabular_candidates
    directory = root / "artifacts/final"
    with evaluation_lock(directory):
        if (directory / "evaluation_state.json").exists():
            raise ValueError("Оценка уже началась. Изменение протокола закрыто")
        if (directory / "frozen_candidates.json").exists():
            return verify_freeze(root, config)
        verify_graph_source(root)
        source = ExperimentSource(root)
        for name in ("conclusions.md", "ablation_results.csv", "oversmoothing_analysis.csv",
                     "embeddings/train_embeddings.npz", "explainability"):
            if not (root / "reports/gnn" / name).exists():
                raise FileNotFoundError(f"Для окончательного выбора требуется reports/gnn/{name}")
        tabular = tabular_candidates(root)
        validate_tabular_candidates(root, tabular)
        candidates = tabular + graph_candidates(root)
        val = source.validation("descriptors")
        for graph in candidates[len(tabular):]:
            stored = pd.read_csv(root / graph["validation_path"], float_precision="round_trip").set_index("row_id")
            pred = graph_predictions(root, graph, val.smiles)
            if not np.allclose(pred, stored.loc[val.row_ids, "y_pred"], rtol=1e-5, atol=1e-5):
                raise ValueError("Инференс графовой модели расходится с Validation")
        roles = _role_index(candidates)
        for c in candidates:
            c["sha256"] = {name: sha256_path(project_file(root, name)) for name in c["artifact_files"]}
        primary = min(candidates, key=candidate_order)["id"]
        pairs = [(primary, roles[k]) for k in sorted(roles)]
        pairs += [(roles["best_gnn"], roles["best_mlp"]), (roles["hybrid"], roles["best_gnn"]),
                  (roles["best_ensemble"], roles["best_classical"])]
        comparisons = []
        for a, b in pairs:
            if a != b and [a, b] not in comparisons and [b, a] not in comparisons:
                comparisons.append([a, b])
        calibration = directory / "calibration.json"
        write_json(calibration, calibrate(root, candidates, source))
        rankings = []
        for source_name, snapshot in (("reports/gnn/leaderboard.csv", "graph_leaderboard.csv"),
                                      ("reports/optimization/final_leaderboard.csv", "tabular_leaderboard.csv")):
            path = directory / snapshot
            with atomic_path(path) as draft:
                draft.write_bytes((root / source_name).read_bytes())
            rankings.append(str(path.relative_to(root)))
        inputs = ["configs/hybrid_scaffold_ids.json", "configs/hybrid_scaffold_cv.json", "configs/graph_features.json",
                  "configs/gnn.json", "configs/optimization.json", "data/processed/splits/hybrid_scaffold/manifest.json",
                  "data/processed/splits/parent_grouped_random/manifest.json", "data/processed/graph_manifest.json",
                  *rankings, str(calibration.relative_to(root))]
        protocol = {"evaluation_version": "1.0", "split_method": "hybrid_scaffold", "training_scope": "train_only",
                    "primary_model": primary, "candidate_artifacts": candidates, "primary_metric": "mae",
                    "secondary_metrics": METRICS, "bootstrap_resamples": 2000, "confidence_level": .95,
                    "bootstrap_unit": "structural_group", "seed": 42, "allow_hyperparameter_changes": False,
                    "allow_test_based_selection": False, "allow_test_evaluation": True, "comparisons": comparisons,
                    "inputs_sha256": {name: sha256_path(root / name) for name in inputs},
                    "random_comparison": {"method": "parent_grouped_random", "candidate": roles["best_classical"],
                                          "training_scope": "train_only", "refit_same_parameters": True}}
        validate_protocol(protocol)
        publish_freeze(config, directory / "frozen_candidates.json", protocol)
        return protocol


def test_assignments(root):
    directory = root / "data/processed/splits/hybrid_scaffold"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    frozen_ids = json.loads((root / "configs/hybrid_scaffold_ids.json").read_bytes())
    with verified_file(directory / "test_ids.npy", frozen_ids["test_ids.npy"]) as stream:
        ids = np.load(stream, allow_pickle=False)
    with verified_file(directory / "assignments.csv", manifest["output_sha256"]["assignments.csv"]) as stream:
        rows = pd.read_csv(stream, usecols=["row_id", "canonical_smiles", "structural_group_id", "split"])
    rows = rows[rows.split == "test"].set_index("row_id", verify_integrity=True).sort_index()
    if not np.array_equal(rows.index, ids) or len(ids) != manifest["test_rows"]:
        raise ValueError("Назначения Test расходятся с зафиксированными индексами")
    return rows


def blind_predictions(root, protocol, rows):
    from .final_candidates import predict_tabular
    predictions = []
    ids, smiles = rows.index.to_numpy(), rows.canonical_smiles.to_numpy()
    for c in protocol["candidate_artifacts"]:
        pred = graph_predictions(root, c, smiles) if c["family"] == "gnn" else predict_tabular(root, c, ids, smiles)
        if pred.shape != ids.shape or not np.isfinite(pred).all():
            raise ValueError(f"Неполный прогноз Test для {c['id']}")
        predictions.append(pd.DataFrame({"row_id": ids, "model_id": c["id"], "y_pred": pred.astype(np.float64)}))
    return pd.concat(predictions, ignore_index=True)


def test_observations(root, rows):
    from ..dataset import load_split
    processed = root / "data/processed"
    combined, y, ids = load_split("test", "combined", processed_dir=processed,
                                  lock_path=root / "configs/hybrid_scaffold_ids.json")
    if not np.array_equal(ids, rows.index):
        raise ValueError("Метки Test расходятся с зафиксированным порядком прогнозов")
    source = ExperimentSource(root)
    train, _, train_ids = source.training_arrays("morgan")
    neighbors = nearest_analogues(combined[:, len(FEATURE_NAMES):], train, ids, train_ids, count=1)
    columns = ["row_id", "Group", "formal_charge", "has_charged_atoms", "num_fragments"]
    context = pd.read_csv(processed / "clean_dataset.csv", usecols=columns).set_index("row_id").loc[ids]
    context = context.rename(columns={"Group": "group"}).join(rows[["structural_group_id"]])
    context["num_heavy_atoms"] = combined[:, FEATURE_NAMES.index("HeavyAtomCount")].astype(int)
    context["similarity"] = neighbors.set_index("row_id").loc[ids, "similarity"]
    context["y_true"] = y
    return context.reset_index()


def verify_outputs(root, hashes):
    for name, digest in hashes.items():
        if sha256_path(project_file(root, name)) != digest:
            raise ValueError(f"Изменён сохранённый результат {name}")


def evaluate_frozen(root, config):
    from ..optimization.prediction_data import publish_directory
    from .final_report import write_final_report
    directory = root / "artifacts/final"
    output = root / "reports/final"
    with evaluation_lock(directory):
        protocol = verify_freeze(root, config)
        digest = sha256_path(config)
        ledger = directory / "evaluation_state.json"
        state = json.loads(ledger.read_bytes()) if ledger.is_file() else {"protocol_sha256": digest, "phase": "frozen"}
        if state["protocol_sha256"] != digest or state["phase"] not in ("frozen", "predicted", "observed", "complete"):
            raise ValueError("Финальная оценка уже связана с другим протоколом или состоянием")
        if state["phase"] == "complete":
            verify_outputs(root, state["output_sha256"])
            return state
        blind_path = directory / "blind_predictions.csv"
        observation_path = directory / "observations.csv"
        rows = test_assignments(root)
        if state["phase"] == "frozen":
            blind = blind_predictions(root, protocol, rows)
            write_table(blind, blind_path)
            state.update(phase="predicted", predictions_sha256=sha256_path(blind_path))
            write_json(ledger, state)
        with verified_file(blind_path, state["predictions_sha256"]) as stream:
            predictions = pd.read_csv(stream, float_precision="round_trip")
        if state["phase"] == "predicted":
            write_table(test_observations(root, rows), observation_path)
            state.update(phase="observed", observations_sha256=sha256_path(observation_path))
            write_json(ledger, state)
        with verified_file(observation_path, state["observations_sha256"]) as stream:
            observations = pd.read_csv(stream, float_precision="round_trip").set_index("row_id", verify_integrity=True)
        predictions = predictions.join(observations.y_true, on="row_id", validate="many_to_one")
        performance = pd.DataFrame([{"model_id": c["id"], "measurement_split": "validation", **c["performance"]}
                                    for c in protocol["candidate_artifacts"]])
        calibration = json.loads((directory / "calibration.json").read_bytes())
        with publish_directory(output) as draft:
            write_final_report(draft, protocol, predictions, observations.drop(columns="y_true"), performance, calibration)
            (draft / "frozen_candidates.json").write_bytes(config.read_bytes())
        outputs = {str(p.relative_to(root)): sha256_path(p) for p in sorted(output.rglob("*")) if p.is_file()}
        state.update(phase="complete", output_sha256=outputs, test_rows=len(rows), evaluated_candidates=len(performance))
        write_json(ledger, state)
        return state
