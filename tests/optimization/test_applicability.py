import numpy as np
import pytest

from pharmalab.fingerprints import extract_fingerprint
from pharmalab.optimization.applicability import (ReferenceDataset, assess_applicability_domain, find_nearest_molecules,
                                                  fold_neighbors, similarity_bins)


def test_neighbors_sort_by_similarity_then_id():
    bits = [extract_fingerprint(s) for s in ("CCO", "CCO", "c1ccccc1")]
    links = find_nearest_molecules("OCC", bits, np.array([9, 2, 4]), 3)
    assert [n["row_id"] for n in links] == [2,9,4]
    assert links[0]["similarity"] == links[1]["similarity"] == 1.
    assert all(0 <= n["similarity"] <= 1 for n in links)


def test_assessment_returns_training_structure_and_experimental_logs():
    smiles = np.array(["CC", "CCO"])
    data = ReferenceDataset(np.stack([extract_fingerprint(s) for s in smiles]), np.array([1, 3]), smiles,
                            np.array([-1., -2.]))
    scored = assess_applicability_domain("OCC", data)
    assert scored["nearest_neighbors"][0] == dict(row_id=3, smiles="CCO", similarity=1., experimental_logs=-2.)
    assert scored["structural_novelty"] == "Very High Similarity"
    assert scored["mean_top5_similarity"] <= scored["max_similarity"]


def test_similarity_boundaries():
    np.testing.assert_array_equal(similarity_bins([0, .2999, .3, .5, .7, .85, 1]), [0,0,1,2,3,4,4])


@pytest.mark.parametrize("bad", [-.01, 1.001, np.nan, np.inf])
def test_invalid_similarity(bad):
    with pytest.raises(ValueError):
        similarity_bins(bad)


def test_oof_neighbors_search_training_fold_only():
    bits = np.array([[1,0],[1,0],[0,1],[1,1]], dtype=np.uint8)
    result = fold_neighbors(bits, np.array([10,20,30,40]), [0,0,1,2])
    assert set(result[result.row_id.eq(10)].train_row_id) == {30,40}
    assert np.all(result.row_id != result.train_row_id)
    assert result.similarity.between(0,1).all()
