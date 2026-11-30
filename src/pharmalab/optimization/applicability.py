from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..fingerprints import MORGAN_CONFIG, extract_fingerprint
from ..split_audit import _bit_vectors
from ..ml.report import nearest_analogues


SIMILARITY_THRESHOLDS = (0.30, 0.50, 0.70, 0.85)
SIMILARITY_LABELS = ("Very Low Similarity", "Low Similarity", "Moderate Similarity",
                     "High Similarity", "Very High Similarity")


def similarity_bins(values):
    scores = np.asarray(values, dtype=np.float64)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Сходство Танимото должно находиться в диапазоне [0, 1]")
    return np.searchsorted(SIMILARITY_THRESHOLDS, scores, side="right")


def find_nearest_molecules(smiles, reference_fingerprints, reference_row_ids, k=5):
    if type(k) is not int or k < 1:
        raise ValueError("Число соседей должно быть положительным целым")
    vectors = _bit_vectors(reference_fingerprints)
    if any(v.GetNumBits() != MORGAN_CONFIG["fingerprint_size"] for v in vectors):
        raise ValueError("Размерность поискового индекса отличается от Morgan этапа 7")
    neighbors = nearest_analogues([extract_fingerprint(smiles)], vectors,
                                  [-1], reference_row_ids, count=k)
    return [{"row_id": int(row.train_row_id), "similarity": float(row.similarity)} for row in neighbors.itertuples()]


@dataclass(frozen=True)
class ReferenceDataset:
    fingerprints: list | np.ndarray
    row_ids: np.ndarray
    smiles: np.ndarray
    experimental_logs: np.ndarray

    @classmethod
    def from_training(cls, source):
        bits, y, ids = source.training_arrays("morgan")
        structures = source.rows["train"].loc[ids, "canonical_smiles"].to_numpy()
        return cls(_bit_vectors(bits), ids, structures, y)


def assess_applicability_domain(smiles, reference_dataset):
    ref = reference_dataset
    if not (len(ref.row_ids) == len(ref.smiles) == len(ref.experimental_logs)):
        raise ValueError("Идентификаторы, структуры и LogS индекса должны быть согласованы")
    neighbors = find_nearest_molecules(smiles, ref.fingerprints, ref.row_ids)
    ids = pd.Index(ref.row_ids)
    for neighbor in neighbors:
        i = ids.get_loc(neighbor["row_id"])
        neighbor.update(smiles=str(ref.smiles[i]), experimental_logs=float(ref.experimental_logs[i]))
    highest = neighbors[0]["similarity"]
    return {"max_similarity": highest, "mean_top5_similarity": float(np.mean([n["similarity"] for n in neighbors])),
            "nearest_neighbors": neighbors, "structural_novelty": SIMILARITY_LABELS[similarity_bins(highest)]}


def fold_neighbors(bits, ids, folds, k=5):
    numbers = np.asarray(folds)
    ids = np.asarray(ids)
    if (numbers.shape != ids.shape or len(bits) != len(ids) or not pd.Index(ids).is_unique
            or pd.isna(numbers).any() or len(np.unique(numbers)) < 2):
        raise ValueError("Некорректное сопоставление строк с контрольными фолдами")
    reports = []
    for fold in sorted(np.unique(numbers)):
        query = numbers == fold
        block = nearest_analogues(bits[query], bits[~query], ids[query], ids[~query], count=k)
        reports.append(block.assign(cv_fold=fold))
    return pd.concat(reports, ignore_index=True).sort_values(["row_id", "neighbor_rank"], ignore_index=True)
