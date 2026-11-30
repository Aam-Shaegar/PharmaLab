import json

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.benchmark_classical import _config, select_experiments
from src.predict_solubility import predict_solubility
from pharmalab.ml.artifacts import save_model
from pharmalab.ml.development import features_from_smiles
from pharmalab.schema import PROJECT_ROOT


def test_full_experiments_and_smoke_defaults():
    matrix = select_experiments("all", "all", "tune")
    assert len(set(matrix)) == len(matrix) == 41
    assert select_experiments("all", "all", "smoke") == [("ridge", "descriptors")]
    assert select_experiments("tanimoto_knn", "descriptors", "tune") == [("tanimoto_knn", "morgan")]
    assert select_experiments("esol_refit", "morgan", "baseline") == [("esol_refit", "esol")]


@pytest.mark.parametrize("key,value", [("allow_test_evaluation", True), ("scale_fingerprints", True),
                                        ("parallel_experiments", 2), ("cv_folds", 2), ("model_threads", 5)])
def test_config_rejects_protocol_changes(tmp_path, key, value):
    original = json.loads((PROJECT_ROOT / "configs/classical_models.json").read_bytes())
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**original, key: value}))
    with pytest.raises(ValueError):
        _config(path, None)


def test_prediction_from_saved_pipeline(tmp_path):
    smiles = ["C", "CCC", "CCO", "CC(C)=O", "c1ccccc1", "C(=O)O"]
    x = features_from_smiles(smiles, "esol")
    model = LinearRegression().fit(x, np.arange(len(smiles)))
    save_model(model, {"feature_set": "esol", "feature_count": 4}, tmp_path)
    np.testing.assert_allclose(predict_solubility(tmp_path, ["OCC"]), model.predict(x[2:3]))
    with pytest.raises(ValueError):
        predict_solubility(tmp_path, ["invalid!"])
