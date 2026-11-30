import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from pharmalab.ml import development
from pharmalab.ml.development import DevelopmentDataset, features_from_smiles


def test_training_loader_uses_only_development_partitions(tmp_path, monkeypatch):
    folder = tmp_path / "data/processed/splits/hybrid_scaffold"
    folder.mkdir(parents=True)
    ids = np.arange(15)
    assignments = pd.DataFrame({"row_id": ids, "canonical_smiles": "CCO", "structural_group_id": ids,
                                "split": ["train"] * 9 + ["validation"] * 3 + ["test"] * 3})
    path = folder / "assignments.csv"
    assignments.to_csv(path, index=False)
    (folder / "manifest.json").write_text(json.dumps({
        "method": "hybrid_scaffold", "output_sha256": {"assignments.csv": hashlib.sha256(path.read_bytes()).hexdigest()},
    }))
    calls = []

    def loader(part, features, **kwargs):
        assert part in ("train", "validation")
        rows = ids[assignments.split.eq(part)]
        calls.append((part, features))
        x = features_from_smiles(["CCO"] * len(rows), features)
        return x, rows * 0.1, rows

    monkeypatch.setattr(development, "load_split", loader)
    data = DevelopmentDataset(tmp_path)
    combined = data.get("combined")
    np.testing.assert_array_equal(combined.train_ids, ids[:9])
    np.testing.assert_array_equal(combined.validation_ids, ids[9:12])
    saved = pd.read_csv(folder / "cv_folds.csv")
    np.testing.assert_array_equal(saved.row_id, combined.train_ids)
    assert sorted(saved.cv_fold.unique()) == [0, 1, 2]
    assert set(calls) == {(part, fs) for part in ("train", "validation") for fs in ("descriptors", "combined")}


@pytest.mark.parametrize("features,width", [("combined", 2065), ("descriptors", 17), ("morgan", 2048), ("esol", 4), ("dummy", 1)])
def test_smiles_inference_validates_and_preserves_feature_order(features, width):
    inputs = ["CCO", "OCC", "c1ccccc1"]
    x = features_from_smiles(inputs, features)
    assert x.shape == (3, width)
    np.testing.assert_allclose(x[0], x[1], rtol=1e-10, atol=1e-10)
    if features == "combined":
        np.testing.assert_allclose(x[:, :17], features_from_smiles(inputs, "descriptors"))
        np.testing.assert_array_equal(x[:, 17:], features_from_smiles(inputs, "morgan"))
    with pytest.raises(ValueError):
        features_from_smiles([""], features)
