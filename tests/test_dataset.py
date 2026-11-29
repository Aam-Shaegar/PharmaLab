import hashlib
import json

import numpy as np
import pytest

from pharmalab.dataset import load_split
from pharmalab.split import METHODS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def files(tmp_path):
    row_ids = np.array([964, 12, 113, 8, 51, 30], dtype=np.int64)
    y = -0.1 * row_ids
    descriptors = row_ids[:, None] + np.linspace(0, 8, 17)[None, :]
    bits = np.zeros((len(row_ids), 2048), dtype=np.uint8)
    bits[np.arange(len(row_ids)), row_ids] = 1
    archive = tmp_path / "features.npz"
    np.savez_compressed(archive, row_ids=row_ids, X_descriptors=descriptors, X_morgan=bits, y=y)
    clean = tmp_path / "clean_dataset.csv"
    clean.write_text("row_id,Solubility\n" + "".join(f"{i},{target}\n" for i, target in zip(row_ids, y)))
    for method in METHODS:
        directory = tmp_path / "splits" / method
        directory.mkdir(parents=True)
        splits = {"train": [12, 113, 964], "validation": [8], "test": [30, 51]}
        checksums = {}
        for split, ids in splits.items():
            path = directory / f"{split}_ids.npy"
            np.save(path, np.array(ids, dtype=np.int64))
            checksums[path.name] = digest(path)
        manifest = {
            "method": method, "features_sha256": digest(archive), "output_sha256": checksums,
            "dataset_sha256": digest(clean), "total_rows": len(row_ids),
            **{f"{split}_rows": len(ids) for split, ids in splits.items()},
        }
        (directory / "manifest.json").write_text(json.dumps(manifest))
        if method == "hybrid_scaffold":
            (tmp_path / "lock.json").write_text(json.dumps(checksums))
    return {"processed_dir": tmp_path, "lock_path": tmp_path / "lock.json"}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("feature_set", "width", "dtype"), [
    ("descriptors", 17, np.float64), ("morgan", 2048, np.uint8), ("combined", 2065, np.float64),
])
def test_loader_returns_measured_values_in_frozen_order(files, method, feature_set, width, dtype):
    x, y, ids = load_split("train", feature_set, method, **files)
    assert x.shape == (3, width) and x.dtype == dtype
    np.testing.assert_array_equal(ids, [12, 113, 964])
    np.testing.assert_array_equal(y, -0.1 * ids)
    assert ids.dtype == np.int64 and y.dtype == np.float64
    if feature_set != "morgan":
        np.testing.assert_array_equal(x[:, :17], ids[:, None] + np.linspace(0, 8, 17)[None, :])
    if feature_set != "descriptors":
        bits = x[:, -2048:]
        np.testing.assert_array_equal(bits.argmax(axis=1), ids)
        assert np.all(bits.sum(axis=1) == 1)


def test_loading_does_not_modify_features_on_disk(files):
    archive = files["processed_dir"] / "features.npz"
    before = digest(archive)
    features, y, ids = load_split("test", "combined", **files)
    features[:] = y[:] = ids[:] = 0
    assert digest(archive) == before
    np.testing.assert_array_equal(load_split("test", "descriptors", **files)[2], [30, 51])


@pytest.mark.parametrize(("split", "features", "method"), [
    ("holdout", "descriptors", "hybrid_scaffold"), ("train", "SMILES", "hybrid_scaffold"),
    ("train", "combined", "../other"),
])
def test_unknown_loader_options_raise(files, split, features, method):
    with pytest.raises(ValueError):
        load_split(split, features, method, **files)


@pytest.mark.parametrize("filename", ["clean_dataset.csv", "features.npz", "splits/hybrid_scaffold/test_ids.npy"])
def test_loader_rejects_changed_inputs(files, filename):
    path = files["processed_dir"] / filename
    with path.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError):
        load_split("test", "descriptors", **files)


def test_primary_ids_stay_frozen_when_local_manifest_changes(files):
    directory = files["processed_dir"] / "splits" / "hybrid_scaffold"
    path = directory / "test_ids.npy"
    np.save(path, np.array([8, 12], dtype=np.int64))
    manifest_file = directory / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["output_sha256"][path.name] = digest(path)
    manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="зафиксированного"):
        load_split("test", "morgan", **files)


@pytest.mark.parametrize("ids", [[51, 51], [51, 30], [8, 99999], [-1, 51], [30., 51.]])
def test_reference_loader_rejects_invalid_id_arrays(files, ids):
    directory = files["processed_dir"] / "splits" / "parent_grouped_random"
    path = directory / "test_ids.npy"
    np.save(path, np.asarray(ids))
    manifest_file = directory / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["output_sha256"][path.name] = digest(path)
    manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_split("test", "descriptors", "parent_grouped_random", **files)
