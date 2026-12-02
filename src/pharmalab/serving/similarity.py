import numpy as np
from rdkit import DataStructs

from ..optimization.applicability import SIMILARITY_LABELS, similarity_bins


class ReferenceIndex:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.ids = data["row_ids"]
            self.smiles = data["smiles"]
            self.measured = data["measured_logs"]
            self.bits = [
                DataStructs.CreateFromBinaryText(row.tobytes())
                for row in data["fingerprints"]
            ]
        if (
            len(self.ids) < 5
            or len(set(self.ids)) != len(self.ids)
            or not np.isfinite(self.measured).all()
            or not len(self.smiles)
            == len(self.ids)
            == len(self.measured)
            == len(self.bits)
        ):
            raise ValueError("Несогласованный индекс обучающих соединений")

    def query(self, molecule, limit=5):
        query = DataStructs.CreateFromBinaryText(
            np.packbits(molecule.fingerprint).tobytes()
        )
        scores = np.asarray(DataStructs.BulkTanimotoSimilarity(query, self.bits))
        order = np.lexsort((self.ids, -scores))[: max(limit, 5)]
        neighbors = [
            {
                "row_id": int(self.ids[i]),
                "smiles": str(self.smiles[i]),
                "similarity": float(scores[i]),
                "measured_logs": float(self.measured[i]),
            }
            for i in order[:limit]
        ]
        maximum = float(scores[order[0]])
        category = SIMILARITY_LABELS[similarity_bins(maximum)].upper().replace(" ", "_")
        return neighbors, {
            "max_similarity": maximum,
            "mean_top5_similarity": float(scores[order[:5]].mean()),
            "category": category,
        }
