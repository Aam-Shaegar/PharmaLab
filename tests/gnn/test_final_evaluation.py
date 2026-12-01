import copy
import json

import pandas as pd
import pytest

from pharmalab.gnn import final_evaluation as final
from pharmalab.gnn.experiment import write_json
from pharmalab.split_files import sha256_path


def create_protocol(root):
    configs = root / "configs"
    configs.mkdir()
    folder = root / "artifacts/final"
    folder.mkdir(parents=True)
    weights = root / "weights"
    weights.write_bytes(b"synthetic")
    candidates = []
    for i, role in enumerate(sorted(final.ROLES)):
        candidates.append({"id": role, "roles": [role], "validation_mae": i, "validation_rmse": i,
                           "group_macro_mae": i, "performance": {"smiles_inference_p95_ms": 1, "model_size_bytes": 1},
                           "artifact_files": ["weights"], "sha256": {"weights": sha256_path(weights)}})
    protocol = {"evaluation_version": "1.0", "split_method": "hybrid_scaffold", "training_scope": "train_only",
                "primary_metric": "mae", "secondary_metrics": final.METRICS, "candidate_artifacts": candidates,
                "primary_model": candidates[0]["id"], "bootstrap_unit": "structural_group", "confidence_level": .95,
                "bootstrap_resamples": 2000, "seed": 42, "allow_test_evaluation": True,
                "allow_hyperparameter_changes": False, "allow_test_based_selection": False,
                "comparisons": [[candidates[0]["id"], candidates[1]["id"]]], "inputs_sha256": {}}
    config = configs / "final_evaluation.json"
    write_json(config, protocol)
    write_json(folder / "frozen_candidates.json", protocol)
    write_json(folder / "calibration.json", {})
    return config, protocol


@pytest.mark.parametrize("field,value", [
    ("allow_test_based_selection", True), ("allow_hyperparameter_changes", True), ("allow_test_evaluation", False),
    ("primary_model", "esol_refit"), ("training_scope", "train_and_validation"), ("comparisons", []),
])
def test_protocol_rejects_policy_change(tmp_path, field, value):
    _, protocol = create_protocol(tmp_path)
    with pytest.raises(ValueError):
        final.validate_protocol({**protocol, field: value})


def test_freeze_binds_copy_and_artifacts(tmp_path):
    config, protocol = create_protocol(tmp_path)
    assert final.verify_freeze(tmp_path, config) == protocol
    (tmp_path / "weights").write_bytes(b"altered")
    with pytest.raises(ValueError, match="сумма"):
        final.verify_freeze(tmp_path, config)
    config.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="замороженного"):
        final.verify_freeze(tmp_path, config)


def test_roles_checked_before_evaluation(tmp_path):
    _, protocol = create_protocol(tmp_path)
    malformed = copy.deepcopy(protocol)
    malformed["candidate_artifacts"].pop()
    with pytest.raises(ValueError):
        final.validate_protocol(malformed)


def test_access_requires_frozen_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "test_assignments", lambda *args: pytest.fail("Test opened without freeze"))
    with pytest.raises(ValueError, match="фиксац"):
        final.evaluate_frozen(tmp_path, tmp_path / "missing.json")


def test_report_retry_reuses_frozen_predictions_and_observations(tmp_path, monkeypatch):
    from pharmalab.gnn import final_report
    config, protocol = create_protocol(tmp_path)
    rows = pd.DataFrame({"row_id": [7, 11]}).set_index("row_id")
    calls = []
    monkeypatch.setattr(final, "test_assignments", lambda *args: rows)

    def blind(root, policy, context):
        calls.append("predict")
        return pd.DataFrame({"row_id": [7, 11], "model_id": [policy["primary_model"]] * 2, "y_pred": [1., 0.]})

    def observed(root, context):
        calls.append("unblind")
        state = json.loads((root / "artifacts/final/evaluation_state.json").read_bytes())
        assert state["predictions_sha256"] == sha256_path(root / "artifacts/final/blind_predictions.csv")
        return pd.DataFrame({"row_id": [7, 11], "y_true": [1., 1.]})

    def report(draft, *args):
        calls.append("report")
        if calls.count("report") == 1:
            raise InterruptedError
        (draft / "test_leaderboard.csv").write_text("ok")

    monkeypatch.setattr(final, "blind_predictions", blind)
    monkeypatch.setattr(final, "test_observations", observed)
    monkeypatch.setattr(final_report, "write_final_report", report)
    with pytest.raises(InterruptedError):
        final.evaluate_frozen(tmp_path, config)
    assert final.evaluate_frozen(tmp_path, config)["phase"] == "complete"
    assert final.evaluate_frozen(tmp_path, config)["phase"] == "complete"
    assert calls == ["predict", "unblind", "report", "report"]
    with pytest.raises(ValueError, match="закрыто"):
        final.freeze_candidates(tmp_path, config)


def test_reproduction_preserves_published_test_protocol(tmp_path):
    config, protocol = create_protocol(tmp_path)
    published = config.read_bytes()
    copy_path = tmp_path / "restored_manifest.json"
    final.publish_freeze(config, copy_path, protocol)
    assert copy_path.read_bytes() == published
    with pytest.raises(ValueError, match="другой эксперимент"):
        final.publish_freeze(config, copy_path, {**protocol, "primary_model": "different"})
    assert copy_path.read_bytes() == config.read_bytes() == published
