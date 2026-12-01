import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pharmalab.gnn import random_comparison as random
from pharmalab.gnn.experiment import write_json
from pharmalab.ml.artifacts import load_model, save_model
from pharmalab.ml.metrics import calculate_metrics
from pharmalab.split_files import sha256_path

from .test_final_evaluation import create_protocol


def prepare(root):
    config, protocol = create_protocol(root)
    method = random.METHOD
    candidate = next(c for c in protocol["candidate_artifacts"] if "best_classical" in c["roles"])
    candidate.update(model_name="ridge", feature_set="descriptors", model_dir="artifacts/classical/ridge")
    source_dir = root / candidate["model_dir"]
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=.75))
    x = np.arange(10 * 17, dtype=np.float64).reshape(10, 17) / 10
    y = np.linspace(-5, 1, 10)
    pipeline.fit(x[:6], np.full(6, 9.5))
    save_model(pipeline, {"cpu_threads": 1}, source_dir)
    candidate["artifact_files"] = [str((source_dir / f).relative_to(root)) for f in ("model.joblib", "metadata.json")]
    candidate["sha256"] = {f: sha256_path(root / f) for f in candidate["artifact_files"]}
    protocol["random_comparison"] = {"method": method, "candidate": candidate["id"],
                                     "training_scope": "train_only", "refit_same_parameters": True}
    processed = root / "data/processed"
    directory = processed / "splits" / method
    directory.mkdir(parents=True)
    (processed / "clean_dataset.csv").write_text("synthetic\n")
    np.savez(processed / "features.npz", y=y, row_ids=np.arange(10, dtype=np.int64),
             X_descriptors=x, X_morgan=np.zeros((10, 2048), dtype=np.uint8))
    groups = {"train": [0, 1, 2, 3, 5, 7], "validation": [6], "test": [4, 8, 9]}
    rows = []
    for group, ids in groups.items():
        np.save(directory / f"{group}_ids.npy", np.array(ids, dtype=np.int64), allow_pickle=False)
        for i in ids:
            rows.append({"row_id": i, "parent_group_id": i, "structural_group_id": i % 4, "split": group})
    pd.DataFrame(rows).to_csv(directory / "assignments.csv", index=False)
    manifest = {"method": method, "total_rows": 10, "features_sha256": sha256_path(processed / "features.npz"),
                "dataset_sha256": sha256_path(processed / "clean_dataset.csv"),
                "output_sha256": {p.name: sha256_path(p) for p in directory.iterdir()},
                **{f"{group}_rows": len(ids) for group, ids in groups.items()}}
    write_json(directory / "manifest.json", manifest)
    scaffold_file = processed / "splits/hybrid_scaffold/manifest.json"
    write_json(scaffold_file, {**manifest, "method": "hybrid_scaffold"})
    protocol["inputs_sha256"] = {str(f.relative_to(root)): sha256_path(f) for f in (scaffold_file, directory / "manifest.json")}
    write_json(config, protocol)
    main = root / "artifacts/final"
    write_json(main / "frozen_candidates.json", protocol)
    reports = root / "reports/final"
    reports.mkdir(parents=True)
    initial_ids = [2, 7, 9]
    scaffold = pd.DataFrame({"model_id": candidate["id"], "row_id": initial_ids, "y_true": y[initial_ids], "y_pred": [9.5] * 3,
                             "structural_group_id": [2, 3, 1]})
    scaffold.to_csv(reports / "test_predictions.csv", index=False)
    metrics = calculate_metrics(scaffold.y_true.to_numpy(), scaffold.y_pred.to_numpy())
    pd.DataFrame([{"model_id": candidate["id"], "count": len(scaffold), **metrics, "macro_group_mae": metrics["mae"]}]).to_csv(
        reports / "test_leaderboard.csv", index=False)
    state = {"phase": "complete", "protocol_sha256": sha256_path(config),
             "output_sha256": {str(p.relative_to(root)): sha256_path(p) for p in reports.iterdir()}}
    write_json(main / "evaluation_state.json", state)
    return config, protocol, state, candidate


@pytest.mark.parametrize("damage", ["missing", "incomplete", "different_digest", "changed_freeze", "changed_main_results", "missing_hash", "changed_plan"])
def test_secondary_split_stays_closed_until_verified_primary(tmp_path, monkeypatch, damage):
    config, protocol, state, _ = prepare(tmp_path)
    main = tmp_path / "artifacts/final"
    ledger = main / "evaluation_state.json"
    if damage == "missing":
        ledger.unlink()
    elif damage == "incomplete":
        write_json(ledger, {**state, "phase": "observed"})
    elif damage == "different_digest":
        write_json(ledger, {**state, "protocol_sha256": "wrong"})
    elif damage == "changed_freeze":
        (tmp_path / "weights").write_bytes(b"modified")
    elif damage == "changed_main_results":
        (tmp_path / "reports/final/test_leaderboard.csv").write_text("altered")
    elif damage == "missing_hash":
        write_json(ledger, {**state, "output_sha256": {}})
    else:
        protocol["random_comparison"]["training_scope"] = "train_and_validation"
        write_json(config, protocol)
        write_json(main / "frozen_candidates.json", protocol)
        write_json(ledger, {**state, "protocol_sha256": sha256_path(config)})
    monkeypatch.setattr(random, "_assignments", lambda *args: pytest.fail("Открыты альтернативные назначения"))
    monkeypatch.setattr(random, "load_split", lambda *args, **kw: pytest.fail("Открыты альтернативные исходные данные"))
    with pytest.raises(ValueError):
        random.run_random_comparison(tmp_path, config)


def test_refit_and_report_retry_reuse_alternative_holdout_once(tmp_path, monkeypatch):
    config, _, _, candidate = prepare(tmp_path)
    directory = tmp_path / "artifacts/final" / random.METHOD
    reports = tmp_path / "reports/final" / random.METHOD
    opened = []
    original_loader = random.load_split
    def load(part, *args, **kwargs):
        opened.append(part)
        return original_loader(part, *args, **kwargs)
    monkeypatch.setattr(random, "load_split", load)
    compare = random._compare
    monkeypatch.setattr(random, "_compare", lambda *args: (_ for _ in ()).throw(InterruptedError()))
    with pytest.raises(InterruptedError):
        random.run_random_comparison(tmp_path, config)
    assert opened == ["train", "test"]
    assert json.loads((directory / "state.json").read_bytes())["phase"] == "observed"
    monkeypatch.setattr(random, "_compare", compare)
    result = random.run_random_comparison(tmp_path, config)
    assert result["phase"] == "complete" and result["test_rows"] == 3
    assert opened == ["train", "test"]
    assert random.run_random_comparison(tmp_path, config) == result
    assert opened == ["train", "test"]
    references = pd.read_csv(reports / "comparison.csv")
    assert set(references["test_rows_in_common"]) == {1}
    assert list(references.split_method) == ["hybrid_scaffold", "parent_grouped_random"]
    assert references.iloc[1].mae < references.iloc[0].mae
    assert references.iloc[1].mae_difference_from_scaffold < 0
    predictions = pd.read_csv(reports / "test_predictions.csv")
    assert predictions.row_id.tolist() == [4, 8, 9]
    assert set(predictions.model_id) == {candidate["id"]}
    weights = load_model(directory)
    source = load_model(tmp_path / candidate["model_dir"])
    assert weights.named_steps["ridge"].alpha == source.named_steps["ridge"].alpha
    assert not np.array_equal(weights.named_steps["ridge"].coef_, source.named_steps["ridge"].coef_)
    assert sha256_path(tmp_path / candidate["model_dir"] / "model.joblib") == result["source_model_sha256"]
    (reports / "test_predictions.csv").write_text("changed")
    with pytest.raises(ValueError, match="Изменён"):
        random.run_random_comparison(tmp_path, config)
    assert opened == ["train", "test"]
