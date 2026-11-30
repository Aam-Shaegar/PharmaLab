import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from pharmalab.ml.artifacts import save_model, write_json
from pharmalab.ml.evaluator import prediction_table
from pharmalab.optimization.ensemble import MolecularEnsembleRegressor, _model_reference, choose_weights, load_ensemble
from pharmalab.optimization.prediction_data import Candidate, aligned_predictions
from pharmalab.split_files import sha256_path


class Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, smiles):
        return np.full(len(smiles), self.value)


@pytest.mark.parametrize("weights", [[1.,-.1], [1.,.1], [.5], [np.nan,.5]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        MolecularEnsembleRegressor([Constant(-2.), Constant(-3.)], weights)


def test_predict_weighted_average_per_smiles():
    model = MolecularEnsembleRegressor([Constant(2),Constant(-4)], [.25,.75])
    np.testing.assert_allclose(model.predict(["CCO","C"]), [-2.5,-2.5])


def test_weight_selection_uses_mean_of_three_folds():
    y = np.zeros(7)
    x = np.column_stack(([0,0,0,0,0,1,1], [1,1,1,1,1,0,0]))
    weights = choose_weights(x, y, [0,0,0,0,0,1,2])
    np.testing.assert_array_equal(weights, [0.,1.])


def test_weight_search_selects_interior_solution():
    x = np.column_stack((np.zeros(9),np.ones(9)))
    np.testing.assert_allclose(choose_weights(x,np.full(9,.3), np.tile(np.arange(3),3)), [.7,.3])


def test_oof_alignment_validates_ids_labels_and_folds(tmp_path):
    ids = np.array([9,4,7])
    table = prediction_table(ids, np.array([5.,7.,9.]), np.array([2.,1.,8.])).assign(cv_fold=[0,1,2])
    path = tmp_path / "oof_predictions.csv"
    table.to_csv(path, index=False)
    actual = pd.Series([7.,9.,5.], index=pd.Index([4,7,9], name="row_id"))
    folds = pd.Series([1,2,0],index=actual.index)
    np.testing.assert_array_equal(aligned_predictions(tmp_path,path.name,actual,folds), [1.,8.,2.])
    with pytest.raises(ValueError):
        aligned_predictions(tmp_path,path.name,actual,folds[::-1].reset_index(drop=True).set_axis(folds.index))
    with pytest.raises(ValueError):
        aligned_predictions(tmp_path,path.name,actual.drop(4))


def test_load_ensemble_verifies_each_referenced_model(tmp_path):
    root = tmp_path / "ensemble"
    root.mkdir()
    refs = []
    for name, dims, constant in [("descriptors",17,2.), ("morgan",2048,8.)]:
        directory = tmp_path / name
        fitted = DummyRegressor(strategy="constant", constant=constant).fit(np.zeros((2,dims)), [1.,2.])
        save_model(fitted, {"feature_set": name, "feature_count": dims}, directory)
        c = Candidate("dummy",name,name,"stage12",directory,directory,1.)
        refs.append(_model_reference(c, root))
    write_json(root / "model_references.json", refs)
    write_json(root / "weights.json", {"model_ids":[r["model_id"] for r in refs],"weights":[.25,.75]})
    write_json(root / "ensemble_config.json", {"sha256":{f:sha256_path(root/f) for f in ("model_references.json","weights.json")}})
    with load_ensemble(root) as model:
        np.testing.assert_allclose(model.predict(["CCO","CC"]), [6.5,6.5])
    with (tmp_path / "morgan" / "model.joblib").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="сумма"):
        with load_ensemble(root):
            pass


def test_incomplete_ensemble_keeps_previous_publication(tmp_path):
    from pharmalab.optimization.prediction_data import publish_directory

    destination = tmp_path / "ensemble"
    with publish_directory(destination) as draft:
        (draft / "weights.json").write_text("[0.7,0.3]")
    with pytest.raises(RuntimeError):
        with publish_directory(destination) as draft:
            (draft / "weights.json").write_text("[1,0]")
            raise RuntimeError("interrupted")
    assert (destination / "weights.json").read_text() == "[0.7,0.3]"
