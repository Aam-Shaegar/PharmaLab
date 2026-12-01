import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch_geometric.data import Batch, Data

from ..dl.preprocessing import transform_features
from ..features import calculate_descriptors
from ..split_files import verified_file
from .graph_build import feature_schema
from .graph_builder import graph_molecule, molecule_to_data
from .models import build_model


def restore_model(folder):
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_bytes())
    hashes = meta["output_sha256"]
    digest = hashes["graph_feature_schema.json"]
    if digest != meta["signature"]["provenance"]["graph_schema_sha256"]:
        raise ValueError("Контрольная сумма схемы графа отличается от использованной при обучении")
    with verified_file(folder / "graph_feature_schema.json", digest) as stream:
        if json.load(stream) != feature_schema():
            raise ValueError("Схема признаков обученной графовой модели несовместима с текущим encoder")
    with verified_file(folder / "model_config.json", hashes["model_config.json"]) as stream:
        model = build_model(**json.load(stream))
    with verified_file(folder / "model.pt", hashes["model.pt"]) as stream:
        model.load_state_dict(torch.load(stream, weights_only=True, map_location="cpu"))
    return model.eval()


class GraphPredictor:
    def __init__(self, model, scaler=None):
        self.model = model.eval()
        self.scaler = scaler
        if (scaler is not None) != (model.architecture == "hybrid"):
            raise ValueError("Гибридному предиктору требуется scaler обучающих дескрипторов")

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        model = restore_model(folder)
        scaler = None
        if model.architecture == "hybrid":
            meta = json.loads((folder / "metadata.json").read_bytes())
            with verified_file(folder / "scaler.joblib", meta["output_sha256"]["scaler.joblib"]) as stream:
                scaler = joblib.load(stream)
        return cls(model, scaler)

    def prepare(self, smiles):
        if isinstance(smiles, str):
            smiles = [smiles]
        molecules = [graph_molecule(s) for s in smiles]
        if not molecules:
            raise ValueError("Для прогноза нужна хотя бы одна молекула")
        graphs = [molecule_to_data(mol) for mol in molecules]
        if self.scaler is not None:
            descriptors = np.stack([
                np.fromiter(calculate_descriptors(mol).values(), dtype=np.float64) for mol in molecules
            ])
            scaled = transform_features(descriptors, self.scaler)
            for graph, row in zip(graphs, scaled, strict=True):
                graph.descriptors = torch.from_numpy(row).reshape(1, -1)
        return graphs

    def predict_smiles(self, smiles, batch_size=128):
        if isinstance(smiles, str):
            smiles = [smiles]
        if batch_size < 1 or not len(smiles):
            raise ValueError("Для прогноза нужны молекулы и положительный размер батча")
        batches = [self.predict(self.prepare(smiles[i:i + batch_size])) for i in range(0, len(smiles), batch_size)]
        return np.concatenate(batches).astype(np.float64)

    @torch.inference_mode()
    def predict(self, graphs):
        if isinstance(graphs, Data):
            graphs = [graphs]
        if not len(graphs):
            raise ValueError("Для прогноза нужен хотя бы один граф")
        batch = Batch.from_data_list(graphs)
        values = self.model(batch).flatten().numpy()
        if len(values) != len(graphs) or not np.isfinite(values).all():
            raise ValueError("Для каждой молекулы требуется один конечный прогноз")
        return values
