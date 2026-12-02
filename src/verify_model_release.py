import argparse
import json
from pathlib import Path

import grpc
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from pharmalab.dl.source import ExperimentSource
from pharmalab.ml.prediction import predict_solubility
from pharmalab.schema import PROJECT_ROOT
from pharmalab.serving.chemistry import Molecule
from pharmalab.serving.contracts import MAX_BATCH, RELEASE_PATH, TRUST_FILE
from pharmalab.serving.inference_engine import InferenceEngine
from pharmalab.serving.model_registry import RuntimeModelRegistry
from pharmalab.v1 import inference_pb2 as pb
from pharmalab.v1.inference_pb2_grpc import MolecularInferenceStub


def golden_structures(root, size=50):
    source = ExperimentSource(root)
    train = source.rows["train"]
    groups = {}
    seen = set()
    for pos in np.random.default_rng(42).permutation(len(train)):
        row = train.iloc[pos]
        smiles = row.canonical_smiles
        if smiles in seen:
            continue
        seen.add(smiles)
        mol = Chem.MolFromSmiles(smiles)
        atoms = mol.GetNumHeavyAtoms()
        key = (
            "small" if atoms <= 5 else "medium" if atoms <= 30 else "large",
            mol.GetRingInfo().NumRings() > 0,
            any(a.GetFormalCharge() for a in mol.GetAtoms()),
        )
        groups.setdefault(key, []).append((int(row.name), smiles))
    result = []
    while len(result) < size:
        for records in groups.values():
            if records and len(result) < size:
                result.append(records.pop())
    return result


def compare(root, releases, trust_file, address, output):
    import torch

    rdBase.DisableLog("rdApp.warning")
    torch.set_num_threads(2)
    root = Path(root)
    structures = golden_structures(root)
    smiles = [value for _, value in structures]
    registry = RuntimeModelRegistry(releases, trust_file)
    engine = InferenceEngine(registry)
    frozen = json.loads((root / "configs/final_evaluation.json").read_bytes())
    original = {m["id"]: root / m["model_dir"] for m in frozen["candidate_artifacts"]}
    rows = []
    with grpc.insecure_channel(address) as channel:
        client = MolecularInferenceStub(channel)
        for key, model in registry.models.items():
            source_id = model.manifest["research_model_id"]
            research = predict_solubility(original[source_id], smiles)
            artifact, served, wire = [], [], []
            for offset in range(0, len(smiles), MAX_BATCH):
                values = smiles[offset : offset + MAX_BATCH]
                molecules = [Molecule(s) for s in values]
                artifact.extend(model.predict(values))
                served.extend(
                    [p["prediction"] for p in engine.predict_many(molecules, model)]
                )
                request = pb.BatchRequest(
                    model=pb.ModelRef(model_id=key[0], version=key[1]),
                    items=[
                        pb.BatchItem(item_id=str(i), smiles=s)
                        for i, s in enumerate(values)
                    ],
                )
                result = client.PredictBatch(request, timeout=90)
                if len(result.results) != len(values) or any(
                    row.WhichOneof("outcome") != "prediction" or row.item_id != str(i)
                    for i, row in enumerate(result.results)
                ):
                    raise ValueError(f"{key} — неполный ответ gRPC")
                wire.extend(r.prediction.prediction for r in result.results)
            for label, scores in (
                ("artifact", artifact),
                ("engine", served),
                ("grpc", wire),
            ):
                np.testing.assert_allclose(
                    scores, research, rtol=1e-5, atol=1e-4, err_msg=f"{key}: {label}"
                )
            for (row_id, s), r, a, e, g in zip(
                structures, research, artifact, served, wire, strict=True
            ):
                rows.append(
                    {
                        "row_id": row_id,
                        "smiles": s,
                        "model_id": key[0],
                        "version": key[1],
                        "research": float(r),
                        "artifact": float(a),
                        "engine": float(e),
                        "grpc": float(g),
                    }
                )
            print(f"{key[0]}: {len(structures)}", flush=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--releases", type=Path, default=RELEASE_PATH)
    parser.add_argument("--trust-file", type=Path, default=TRUST_FILE)
    parser.add_argument("--grpc-address", default="127.0.0.1:50051")
    parser.add_argument("--output", default="reports/release/golden_predictions.csv")
    args = parser.parse_args()
    compare(args.root, args.releases, args.trust_file, args.grpc_address, args.output)


if __name__ == "__main__":
    main()
