import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from pharmalab.gnn import final_candidates
from pharmalab.gnn.final_candidates import predict_tabular, tabular_candidates, validate_tabular_candidates
from pharmalab.ml.artifacts import save_model, write_json
from pharmalab.ml.evaluator import prediction_table
from pharmalab.optimization.ranking import rank_models, shortlist
from pharmalab.split_files import sha256_path


def save_predictions(directory, metric_row):
    y = np.array([0., 1., 2.])
    estimates = y + metric_row["validation_mae"]
    table = prediction_table(np.arange(3), y, estimates)
    table.to_csv(directory / "validation_predictions.csv", index=False)
    table.assign(cv_fold=[0, 1, 2]).to_csv(directory / "oof_predictions.csv", index=False)
    write_json(directory / "metrics.json", dict(metric_row, fit_time_seconds=0.1))
    return ["metrics.json", "oof_predictions.csv", "validation_predictions.csv"]


def leaf(root, name, family, error, stage="stage10"):
    directory = root / "artifacts" / stage / name
    model = DummyRegressor().fit([[0], [1]], [0., 2.])
    info = {"model_name": name, "feature_set": "dummy", "feature_count": 1, "test_evaluated": False}
    save_model(model, info, directory)
    row = {"model_id": f"{stage}:{name}:dummy", "model_name": name, "model_family": family,
           "feature_set": "dummy", "origin": stage, "status": "success", "validation_mae": error,
           "validation_rmse": error, "cv_mae": error, "oof_mae": error, "group_macro_mae": error,
           "inference_p95_ms": .5, "smiles_inference_p95_ms": 1., "model_size_bytes": 100,
           "artifact_path": str((directory / "model.joblib").relative_to(root))}
    outputs = save_predictions(directory, row) + ["model.joblib"]
    meta = json.loads((directory / "metadata.json").read_bytes())
    meta["output_sha256"] = {name: sha256_path(directory / name) for name in outputs}
    write_json(directory / "metadata.json", meta)
    return row


@pytest.fixture
def archived_models(tmp_path, monkeypatch):
    root = tmp_path
    dummy = leaf(root, "dummy_median", "baseline", 3.0)
    esol = leaf(root, "esol_refit", "baseline", 2.0)
    classical = leaf(root, "ridge", "linear", 0.8)
    neural = leaf(root, "mlp_small", "mlp", 0.9, "stage11")
    row = dict(classical, model_name="ensemble_weighted", model_id="stage12:ensemble_weighted:mixed", feature_set="mixed",
               model_family="ensemble", origin="stage12", validation_mae=0.7, validation_rmse=0.7)
    directory = root / "artifacts/ensemble"
    directory.mkdir()
    ensemble_path = directory / "ensemble_config.json"
    row["artifact_path"] = str(ensemble_path.relative_to(root))
    references = []
    for member in [classical, neural]:
        path = (root / member["artifact_path"]).parent
        files = {f: sha256_path(path / f) for f in ("model.joblib", "metadata.json")}
        references.append({"model_id": member["model_id"], "model_name": member["model_name"], "feature_set": "dummy",
                           "directory": "../" + str(path.relative_to(root / "artifacts")), "sha256": files})
    write_json(directory / "model_references.json", references)
    write_json(directory / "weights.json", {"model_ids": [r["model_id"] for r in references], "weights": [0.5, 0.5]})
    config = {"strategy": "weighted", "sha256": {f: sha256_path(directory / f) for f in ("weights.json", "model_references.json")}}
    write_json(ensemble_path, config)
    outputs = save_predictions(directory, row) + ["weights.json", "model_references.json", "ensemble_config.json"]
    write_json(directory / "metadata.json", {"output_sha256": {f: sha256_path(directory / f) for f in outputs},
                                             "test_evaluated": False})
    output = root / "reports/optimization"
    output.mkdir(parents=True)
    ranked = rank_models(pd.DataFrame([dummy, esol, classical, neural, row]))
    ranked.to_csv(output / "final_leaderboard.csv", index=False)
    shortlist(ranked).to_csv(output / "shortlist.csv", index=False)
    monkeypatch.setattr(final_candidates, "ExperimentSource", lambda root: SimpleNamespace(provenance={}))
    return root


def test_candidate_roles_deduplicate_shared_single_and_freeze_member_files(archived_models):
    root = archived_models
    candidates = tabular_candidates(root)
    assert len(candidates) == 5
    classical = next(c for c in candidates if c["family"] == "linear")
    assert classical["roles"] == ["best_classical", "lightweight"]
    ensemble = next(c for c in candidates if c["family"] == "ensemble")
    assert len(ensemble["member_oof"]) == 2
    assert set(classical["artifact_files"]).issubset(ensemble["artifact_files"])
    assert all(not Path(f).is_absolute() for f in ensemble["artifact_files"])
    np.testing.assert_array_equal(predict_tabular(root, ensemble, [20, 2], ["CCO", "C"]), [1.0, 1.0])


def test_candidate_rejects_modified_ensemble_member(archived_models):
    root = archived_models
    path = root / "artifacts/stage11/mlp_small/model.joblib"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        tabular_candidates(root)


@pytest.mark.parametrize("ids,smiles", [([0, 0], ["C", "CC"]), ([0, 1], ["C"]), ([1.2], ["C"]), ([[2]], ["C"])])
def test_rejects_unaligned_candidate_inference(tmp_path, ids, smiles):
    with pytest.raises(ValueError):
        predict_tabular(tmp_path, {"id": "candidate", "model_dir": "artifacts/model"}, ids, smiles)


def test_validation_rejects_oof_ensemble_with_other_weights(archived_models, monkeypatch):
    root = archived_models
    entries = [c for c in tabular_candidates(root) if c["family"] == "ensemble"]
    archive = entries[0]
    archive["cv_mae"], archive["oof_mae"] = archive["validation_mae"], archive["validation_mae"]
    y = pd.Series(np.arange(3, dtype=np.float64), index=pd.Index(range(3), name="row_id"))
    rows = pd.DataFrame({"canonical_smiles": ["C", "CC", "CCO"]}, index=y.index)
    monkeypatch.setattr(final_candidates, "ExperimentSource", lambda root: SimpleNamespace(rows={"validation": rows}))
    monkeypatch.setattr(final_candidates, "reference_targets", lambda source, partition: y)
    monkeypatch.setattr(final_candidates, "fold_series", lambda source: pd.Series(range(3), index=y.index))
    with pytest.raises(ValueError, match="весам ансамбля"):
        validate_tabular_candidates(root, entries)
