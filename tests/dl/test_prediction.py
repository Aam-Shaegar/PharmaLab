import json
import subprocess
import sys

import joblib
import numpy as np
import pytest
from joblib.externals.loky import ProcessPoolExecutor
from joblib.externals.loky.backend import get_context

from pharmalab.ml.artifacts import save_model
from pharmalab.ml.development import features_from_smiles
from pharmalab.schema import PROJECT_ROOT
from pharmalab.split_files import sha256_path
from src.predict_solubility import predict_solubility


@pytest.fixture
def saved_mlp(tmp_path):
    import torch

    from pharmalab.dl.models.mlp import MolecularMLP
    from pharmalab.dl.preprocessing import fit_preprocessor, transform_features

    smiles = ["CCO", "CC(=O)O", "c1ccccc1"]
    x = features_from_smiles(smiles, "combined")
    prep = fit_preprocessor(x, "combined")
    config = {"input_dim": x.shape[1], "hidden_dims": [8], "dropout": 0.2}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = MolecularMLP(**config).eval()
    joblib.dump(prep, tmp_path / "preprocessor.joblib")
    torch.save(model.state_dict(), tmp_path / "model.pt")
    (tmp_path / "model_config.json").write_text(json.dumps(config))
    metadata = {"feature_set": "combined", "feature_count": x.shape[1], "cpu_threads": 1,
                "output_sha256": {p.name: sha256_path(p) for p in tmp_path.iterdir()}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with torch.inference_mode():
        expected = model(torch.from_numpy(transform_features(x, prep)))[:, 0].numpy().copy()
    return tmp_path, smiles, expected


def test_mlp_prediction_from_smiles_cli(saved_mlp):
    directory, smiles, expected = saved_mlp
    process = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src/predict_solubility.py"),
         "--artifact", str(directory / "model.pt"), *smiles],
        cwd=PROJECT_ROOT, capture_output=True, check=True, text=True,
    )
    rows = [json.loads(line) for line in process.stdout.splitlines()]
    assert [row["smiles"] for row in rows] == smiles
    np.testing.assert_allclose([row["predicted_logs"] for row in rows], expected, rtol=1e-6, atol=1e-6)


def test_mlp_directory_prediction_and_preprocessor_checksum(saved_mlp):
    directory, smiles, expected = saved_mlp
    np.testing.assert_allclose(predict_solubility(directory, smiles), expected, atol=1e-6)
    with (directory / "preprocessor.joblib").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="сумма"):
        predict_solubility(directory, smiles)


def _predict_booster_first(mlp, booster, smiles):
    from xgboost import XGBRegressor

    x = features_from_smiles(smiles, "descriptors")
    model = XGBRegressor(n_estimators=3, n_jobs=2).fit(x, [-1., -3., -4.])
    save_model(model, {"feature_set": "descriptors", "feature_count": 17, "model_name": "xgboost"}, booster)
    return model.predict(x), [predict_solubility(path, smiles) for path in (booster, mlp, booster)]


def test_interleaved_xgboost_and_mlp_predictions(saved_mlp):
    directory, smiles, mlp_expected = saved_mlp
    booster = directory / "booster"
    with ProcessPoolExecutor(max_workers=1, context=get_context("loky")) as worker:
        expected, (first, network, last) = worker.submit(_predict_booster_first, directory, booster, smiles).result()
    np.testing.assert_allclose(first, expected)
    np.testing.assert_allclose(last, expected)
    np.testing.assert_allclose(network, mlp_expected, atol=1e-6)
    for path, reference in ((directory, mlp_expected), (booster, expected), (directory, mlp_expected)):
        np.testing.assert_allclose(predict_solubility(path, smiles), reference, atol=1e-6)
