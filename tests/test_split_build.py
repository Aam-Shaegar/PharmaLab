import json

import numpy as np
import pandas as pd
import pytest

from pharmalab.clean_build import prepare_dataset
from pharmalab.dataset import load_split
from pharmalab.features import FEATURE_NAMES
from pharmalab.schema import PROJECT_ROOT
from pharmalab.split import METHODS, SPLIT_NAMES
from pharmalab.split_build import build_splits, read_inputs
from pharmalab.split_files import sha256_path


@pytest.fixture
def project(tmp_path):
    config = tmp_path / "configs"
    config.mkdir()
    split = json.loads((PROJECT_ROOT / "configs" / "split.json").read_bytes())
    (config / "split.json").write_text(json.dumps({**split, "singleton_exceptions": []}))
    policy = json.loads((PROJECT_ROOT / "configs" / "cleaning.json").read_bytes())
    smiles = ["C", "CCO", "COC", "CCl", "CC#N", "C1CCCCC1", "c1ccccc1", "c1ccncc1", "CCCC", "NCCC"]
    frame = pd.DataFrame({"SMILES": smiles, "ID": [f"ref-{i}" for i in range(len(smiles))],
                          "Solubility": np.linspace(-5, 1, len(smiles)),
                          "row_id": np.arange(len(smiles)) * 7 + 2})
    clean = prepare_dataset(frame, policy)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    clean.clean.to_csv(processed / "clean_dataset.csv", index=False)
    np.savez_compressed(processed / "features.npz", **{k: v[::-1] for k, v in clean.arrays.items()})
    (processed / "cleaning_manifest.json").write_text(json.dumps({
        "descriptor_names": list(FEATURE_NAMES), "kept_rows": len(smiles),
        "output_sha256": {name: sha256_path(processed / name) for name in ("clean_dataset.csv", "features.npz")},
    }))
    return tmp_path


def test_build_verifies_frozen_indices_and_reproduces_both_protocols(project):
    processed = project / "data" / "processed"
    lock = project / "configs" / "hybrid_scaffold_ids.json"
    manifests = build_splits(project, initialize_lock=True)
    assert build_splits(project) == manifests
    assert build_splits(project, rebuild_scaffolds=True) == manifests
    clean = pd.read_csv(processed / "clean_dataset.csv").set_index("row_id")
    frozen = json.loads(lock.read_bytes())
    for method in METHODS:
        manifest = manifests[method]
        assert [manifest[f"{s}_rows"] for s in SPLIT_NAMES] == [8, 1, 1]
        assert manifest["row_overlap"] == manifest["parent_overlap"] == 0
        for name in SPLIT_NAMES:
            x, y, ids = load_split(name, "combined", method, processed_dir=processed, lock_path=lock)
            assert x.shape == (len(ids), 2065)
            np.testing.assert_array_equal(y, clean.loc[ids, "Solubility"])
    assert manifest["total_rows"] == len(clean)
    primary = processed / "splits" / "hybrid_scaffold"
    assert {k: sha256_path(primary / k) for k in frozen} == frozen
    before = (primary / "manifest.json").read_bytes()
    lock.write_text(json.dumps({**frozen, "test_ids.npy": "damaged"}))
    with pytest.raises(ValueError, match="зафиксированных"):
        build_splits(project, initialize_lock=True)
    assert (primary / "manifest.json").read_bytes() == before


def test_split_rejects_changed_input_before_grouping(project):
    processed = project / "data" / "processed"
    with (processed / "clean_dataset.csv").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        read_inputs(processed)


def test_cold_rebuild_recovers_corrupt_scaffolds_without_changing_test(project):
    original = build_splits(project, initialize_lock=True)
    metadata = project / "data" / "processed" / "scaffold_metadata.csv"
    with metadata.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="scaffold_metadata.csv"):
        build_splits(project)
    assert build_splits(project, rebuild_scaffolds=True) == original


def test_grouping_failure_preserves_source_row_for_diagnosis(project):
    processed = project / "data" / "processed"
    clean = pd.read_csv(processed / "clean_dataset.csv")
    clean.loc[0, "canonical_smiles"] = "C1CC"
    clean.to_csv(processed / "clean_dataset.csv", index=False)
    manifest = processed / "cleaning_manifest.json"
    data = json.loads(manifest.read_bytes())
    data["output_sha256"]["clean_dataset.csv"] = sha256_path(processed / "clean_dataset.csv")
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="row_id=2"):
        build_splits(project, initialize_lock=True)
    error = json.loads((project / "reports" / "split" / "grouping_error.json").read_bytes())
    assert error["row_id"] == 2 and error["canonical_smiles"] == "C1CC"
    assert not (project / "configs" / "hybrid_scaffold_ids.json").exists()
