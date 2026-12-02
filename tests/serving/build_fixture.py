import argparse
from pathlib import Path

import numpy as np
from rdkit import rdBase
from sklearn.dummy import DummyRegressor

from pharmalab.features import FEATURE_NAMES
from pharmalab.fingerprints import MORGAN_CONFIG, extract_fingerprint
from pharmalab.ml.artifacts import save_model
from pharmalab.serving.contracts import PROPERTY, TARGET, VERSION
from pharmalab.serving.release import payload, write
from pharmalab.split_files import sha256_path


def build_fixture(output, trust_file, trained_at=None):
    output = Path(output)
    key = "ci-regressor"
    relative = Path("aqueous-solubility") / key / VERSION
    folder = output / relative
    folder.mkdir(parents=True, exist_ok=True)
    values = np.asarray([0.25, 0.0, -1.0, -2.0, -3.0, -4.0])
    structures = np.array(["CCO", "CC", "CO", "CCC", "CCCO", "CCCC"])
    model = DummyRegressor(strategy="mean").fit(np.zeros((len(values), 1)), values)
    save_model(model, {"feature_set": "dummy"}, folder)
    np.savez_compressed(
        folder / "reference_molecules.npz",
        row_ids=np.arange(len(values)),
        smiles=structures,
        measured_logs=values,
        fingerprints=np.packbits(
            np.stack([extract_fingerprint(s) for s in structures]), axis=1
        ),
    )
    (folder / "model_card.md").write_text("CI fixture with synthetic labels.\n")
    write(
        folder / "feature_schema.json",
        {
            "version": "1.0",
            "descriptors": list(FEATURE_NAMES),
            "fingerprint": dict(MORGAN_CONFIG),
        },
    )
    manifest = {
        "manifest_version": "1.0",
        "model_id": key,
        "model_version": VERSION,
        "property_id": PROPERTY,
        "target": TARGET,
        "feature_schema_version": "1.0",
        "runtime": "baseline",
        "feature_set": "dummy",
        "training_scope": "train_only",
        "rdkit_version": rdBase.rdkitVersion,
        "runtime_versions": {},
        "evaluation": {},
        "capabilities": {
            "single_prediction": True,
            "batch_prediction": True,
            "similarity_search": True,
            "prediction_interval": False,
            "explainability": False,
        },
        "files": payload(folder),
    }
    if trained_at is not None:
        manifest["trained_at"] = trained_at
    write(folder / "manifest.json", manifest)
    trust = {
        "schema_version": "1.0",
        "models": [
            {
                "model_id": key,
                "version": VERSION,
                "state": "ACTIVE",
                "directory": str(relative),
                "manifest_sha256": sha256_path(folder / "manifest.json"),
            }
        ],
    }
    trust_file = Path(trust_file)
    trust_file.parent.mkdir(parents=True, exist_ok=True)
    write(trust_file, trust)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trust-file", required=True, type=Path)
    args = parser.parse_args()
    build_fixture(args.output, args.trust_file)
