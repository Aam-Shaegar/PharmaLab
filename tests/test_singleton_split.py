import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from pharmalab.clean_build import prepare_dataset
from pharmalab.dataset import load_split
from pharmalab.features import FEATURE_NAMES
from pharmalab.scaffolds import get_generic_scaffold, get_murcko_scaffold
from pharmalab.schema import PROJECT_ROOT
from pharmalab.split import METHODS, SPLIT_NAMES
from pharmalab.split_build import build_splits
from pharmalab.split_files import sha256_path


A2388 = (
    "CC(O)C(=O)O.CCN(CC)CCCNc1nc(Nc2ccc(N=Nc3c(S(=O)(=O)O)cc4cc(S(=O)(=O)O)"
    "cc(Nc5nc(NCC(C)N)nc(NCC(C)N)n5)c4c3O)cc2)nc(Nc2ccc(N=Nc3c(S(=O)(=O)O)cc4"
    "cc(S(=O)(=O)O)cc(Nc5nc(NCC(C)N)nc(NCC(C)N)n5)c4c3O)cc2)n1"
)


def make_project(root, *, row_id=1376, identifier="A-2388", smiles=A2388, analogue=None):
    config = root / "configs"
    config.mkdir()
    (config / "split.json").write_bytes((PROJECT_ROOT / "configs" / "split.json").read_bytes())
    structures = ["C", "CCO", "COC", "CC(C)=O", "CCl", "C1CCCCC1", "c1ccccc1", "c1ccncc1", "CCCC"]
    if analogue is not None:
        structures[-1] = analogue
    raw = pd.DataFrame({
        "row_id": [17 + 3 * i for i in range(9)] + [row_id],
        "ID": [f"sample-{i}" for i in range(9)] + [identifier],
        "SMILES": [*structures, smiles], "Solubility": np.arange(10) * 0.125,
    })
    policy = json.loads((PROJECT_ROOT / "configs" / "cleaning.json").read_bytes())
    result = prepare_dataset(raw, policy)
    assert result.excluded.empty
    data = root / "data" / "processed"
    data.mkdir(parents=True)
    result.clean.to_csv(data / "clean_dataset.csv", index=False)
    np.savez_compressed(data / "features.npz", **{key: values[::-1] for key, values in result.arrays.items()})
    (data / "cleaning_manifest.json").write_text(json.dumps({
        "descriptor_names": list(FEATURE_NAMES), "kept_rows": len(raw),
        "output_sha256": {name: sha256_path(data / name) for name in ("clean_dataset.csv", "features.npz")},
    }))
    return data


def test_approved_singleton_preserves_source_features_in_both_protocols(tmp_path):
    data = make_project(tmp_path)
    approved = json.loads((tmp_path / "configs" / "split.json").read_bytes())["singleton_exceptions"]
    assert approved == [{
        "row_id": 1376, "id": "A-2388", "canonical_smiles_sha256": hashlib.sha256(A2388.encode()).hexdigest(),
    }]
    before = {name: sha256_path(data / name) for name in ("clean_dataset.csv", "features.npz")}
    manifests = build_splits(tmp_path, initialize_lock=True)
    assert build_splits(tmp_path) == manifests
    assert {name: sha256_path(data / name) for name in before} == before
    metadata = pd.read_csv(data / "scaffold_metadata.csv").set_index("row_id")
    assert metadata.at[1376, "parent_status"] == "unresolved_singleton"
    assert pd.isna(metadata.at[1376, "grouping_parent"])
    evidence, = json.loads((tmp_path / "reports" / "split" / "singleton_evidence.json").read_bytes())
    assert evidence["row_id"] == 1376 and evidence["compared_rows"] == len(metadata) - 1
    assert evidence["source_scaffold_matches"] == evidence["parent_graph_matches"] == evidence["parent_core_matches"] == 0
    lock = tmp_path / "configs" / "hybrid_scaffold_ids.json"
    with np.load(data / "features.npz", allow_pickle=False) as archive:
        pos = archive["row_ids"].tolist().index(1376)
        expected = np.concatenate((archive["X_descriptors"][pos], archive["X_morgan"][pos]))
        target = archive["y"][pos]
    for method in METHODS:
        frame = pd.read_csv(data / "splits" / method / "assignments.csv").set_index("row_id")
        original = frame.loc[1376]
        assert original["canonical_smiles"] == A2388
        assert (frame["parent_group_id"] == original["parent_group_id"]).sum() == 1
        assert (frame["structural_group_id"] == original["structural_group_id"]).sum() == 1
        x, y, ids = load_split(original["split"], "combined", method, processed_dir=data, lock_path=lock)
        positions = np.flatnonzero(ids == 1376)
        assert len(positions) == 1
        np.testing.assert_array_equal(x[positions[0]], expected)
        assert y[positions[0]] == target


@pytest.mark.parametrize(("changed", "reason"), [
    ({"identifier": "other-id"}, "ID или SHA-256"), ({"row_id": 1377}, "ровно один раз"),
    ({"smiles": "C#N"}, "ID или SHA-256"),
])
def test_singleton_binding_requires_all_three_source_fields(tmp_path, monkeypatch, changed, reason):
    data = make_project(tmp_path, **changed)
    monkeypatch.setattr("pharmalab.scaffolds.MAX_TAUTOMERS", 100)
    with pytest.raises(ValueError, match=reason):
        build_splits(tmp_path, initialize_lock=True)
    assert not (data / "splits").exists()
    assert not (tmp_path / "configs" / "hybrid_scaffold_ids.json").exists()


def test_policy_rejects_a_second_exception_even_with_matching_identity(tmp_path):
    data = make_project(tmp_path)
    path = tmp_path / "configs" / "split.json"
    config = json.loads(path.read_bytes())
    config["singleton_exceptions"].append({
        "row_id": 26, "id": "sample-3", "canonical_smiles_sha256": hashlib.sha256(b"CC(C)=O").hexdigest(),
    })
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="одно явно зарегистрированное исключение"):
        build_splits(tmp_path, initialize_lock=True)
    assert not (data / "splits").exists()


@pytest.mark.parametrize("collision", ["raw_scaffold", "parent_core"])
def test_structural_collision_stops_publication(tmp_path, collision):
    if collision == "raw_scaffold":
        analogue = "C" * 90 + "." + get_murcko_scaffold(A2388)
        reason = "исходный каркас 1, родительский граф 0, циклическое ядро 0"
    else:
        analogue = get_generic_scaffold(A2388)
        reason = "исходный каркас 0, родительский граф 0, циклическое ядро 1"
        assert get_murcko_scaffold(analogue) != get_murcko_scaffold(A2388)
    data = make_project(tmp_path, analogue=analogue)
    with pytest.raises(ValueError, match=reason):
        build_splits(tmp_path, initialize_lock=True)
    assert not (data / "splits").exists()
    assert not (data / "scaffold_metadata.csv").exists()
    assert not (tmp_path / "configs" / "hybrid_scaffold_ids.json").exists()


def test_another_unfinished_enumeration_preserves_previously_published_indices(tmp_path, monkeypatch):
    data = make_project(tmp_path)
    build_splits(tmp_path, initialize_lock=True)
    lock = tmp_path / "configs" / "hybrid_scaffold_ids.json"
    published = [lock, *(path for path in (data / "splits").rglob("*") if path.is_file())]
    before = {path: sha256_path(path) for path in published}
    monkeypatch.setattr("pharmalab.scaffolds.MAX_TAUTOMERS", 1)
    with pytest.raises(ValueError, match="MaxTautomersReached"):
        build_splits(tmp_path, rebuild_scaffolds=True)
    assert {path: sha256_path(path) for path in published} == before
    error = json.loads((tmp_path / "reports" / "split" / "grouping_error.json").read_bytes())
    assert error["row_id"] == 26
    assert error["canonical_smiles"] == "CC(C)=O"


def test_frozen_aqsoldb_indices_match_lock_and_cover_all_clean_records():
    directory = PROJECT_ROOT / "data" / "processed" / "splits" / "hybrid_scaffold"
    manifest = json.loads((PROJECT_ROOT / "configs" / "hybrid_scaffold_ids.json").read_bytes())
    assert set(manifest) == {f"{split}_ids.npy" for split in SPLIT_NAMES}
    parts = []
    for split in SPLIT_NAMES:
        path = directory / f"{split}_ids.npy"
        assert sha256_path(path) == manifest[path.name]
        ids = np.load(path, allow_pickle=False)
        assert ids.dtype == np.int64 and ids.ndim == 1 and len(ids) > 0
        assert np.all(ids[1:] > ids[:-1])
        parts.append(ids)
    assert [len(ids) for ids in parts] == [7984, 998, 998]
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.delete(np.arange(9982), [4792, 5043]))
    assert 1376 in parts[2]
