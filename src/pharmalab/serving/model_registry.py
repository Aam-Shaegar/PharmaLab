import json
import logging
from dataclasses import dataclass
from pathlib import Path

from .chemistry import Molecule
from .contracts import RELEASE_PATH, TRUST_FILE
from .errors import InvalidInput, InvalidRelease, ModelNotReady, UnknownModel
from .metrics import record_reference
from .model_loader import load_adapter, read, verify_release
from .predictor import PreparedPredictor
from .similarity import ReferenceIndex

TRAINING_DATES_BY_MANIFEST = {
    "f6b382964ebeb132a180cd85490131509ceaac88b0497d1bbd02cb5f31c7d7c3": "2026-11-30",
    "8f527291352ce49afdbc28f28858d0eb3fa2d7564d37f7e77991dc4b8a16e201": "2026-11-30",
    "db13267ff5fc43470e754d7ffb492dc5c12f6696c9f83eba229f97a6c2a8efa7": "2026-12-01",
    "3e01bb770c51382dc8bcc4cd33c41d2489851b20578b884cdf3662f0b71252e5": "2026-12-01",
    "e97a828960e0261848b380b0b4cc3eaeb1d341a1a6b1bfeada16a580eda25a98": "2026-12-01",
    "115b77c528447b4757c2c1f8f5b4dae25aaeaca2b2656a2913168c548e8056cb": "2026-12-01",
    "367783cea20fb929665828be5cf139c5b82aee36a5561ec24f9ee32537cda8fc": "2026-12-02",
    "b79a9dad147aa482b68e7960f70d61f55c26edb2a9739c344643dd354be59dcc": "2026-12-02",
}


@dataclass(frozen=True)
class LoadedModel:
    entry: dict
    manifest: dict
    predictor: PreparedPredictor
    reference: ReferenceIndex
    calibration: dict | None
    card: str
    artifact_size_bytes: int

    def predict(self, smiles: list[str]) -> list[float]:
        return self.predictor.predict([Molecule(s) for s in smiles]).tolist()

    def info(self):
        m = self.manifest
        return {
            "model": {"model_id": m["model_id"], "version": m["model_version"]},
            "property_id": m["property_id"],
            "state": self.entry["state"],
            "capabilities": m["capabilities"],
            "evaluation": m["evaluation"],
            "feature_schema_version": m["feature_schema_version"],
            "runtime": m["runtime"],
            "model_card": self.card,
            "manifest_hash": self.entry["manifest_sha256"],
            "algorithm": m["research_model_id"].split(":")[1]
            if "research_model_id" in m
            else m["runtime"],
            "representation": m["feature_set"],
            "artifact_size_bytes": self.artifact_size_bytes,
            "trained_at": m.get("trained_at")
            or TRAINING_DATES_BY_MANIFEST.get(self.entry["manifest_sha256"]),
        }


class RuntimeModelRegistry:
    def __init__(self, root=RELEASE_PATH, trust_file=TRUST_FILE):
        self.root = Path(root).resolve()
        catalog = read(Path(trust_file))
        self.entries = {(e["model_id"], e["version"]): e for e in catalog["models"]}
        active = [k for k, e in self.entries.items() if e["state"] == "ACTIVE"]
        if (
            len(active) != 1
            or len(self.entries) != len(catalog["models"])
            or catalog["schema_version"] != "1.0"
        ):
            raise InvalidRelease("Каталог должен содержать ровно одну активную версию")
        (self.active,) = active
        self.models = {}
        self.references = {}
        for key, entry in self.entries.items():
            if entry["state"] in ("AVAILABLE", "ACTIVE"):
                self.load_model(*key)
            elif entry["state"] not in ("REGISTERED", "RETIRED"):
                raise InvalidRelease("Неизвестное состояние версии модели")

    def load_model(self, model_id, version):
        key = (model_id, version)
        if key in self.models:
            return
        if key not in self.entries:
            raise UnknownModel("Версия модели не зарегистрирована")
        if self.entries[key]["state"] not in ("ACTIVE", "AVAILABLE"):
            raise ModelNotReady("Версия модели недоступна для инференса")
        entry = self.entries[key]
        folder, manifest = verify_release(self.root, entry)
        predictor = load_adapter(folder, manifest["runtime"], manifest["feature_set"])
        digest = manifest["files"]["reference_molecules.npz"]
        if digest not in self.references:
            self.references[digest] = ReferenceIndex(folder / "reference_molecules.npz")
        calibration = (
            read(folder / "calibration.json")
            if manifest["capabilities"]["prediction_interval"]
            else None
        )
        self.models[key] = LoadedModel(
            entry,
            manifest,
            predictor,
            self.references[digest],
            calibration,
            (folder / "model_card.md").read_text(),
            sum((folder / f).stat().st_size for f in manifest["files"]),
        )
        profile = folder / "reference_profile.json"
        if profile.is_file():
            record_reference(manifest["model_id"], read(profile), calibration)
        logging.getLogger("pharmalab.inference").info(
            json.dumps(
                {
                    "level": "INFO",
                    "service": "ml",
                    "event": "model_loaded",
                    "model_id": model_id,
                    "model_version": version,
                    "manifest_hash": entry["manifest_sha256"],
                }
            )
        )

    def get_model(self, model_id="", version=""):
        if bool(model_id) != bool(version):
            raise InvalidInput("Укажите идентификатор и версию модели вместе")
        key = (model_id, version) if model_id else self.active
        if key not in self.entries:
            raise UnknownModel("Версия модели не зарегистрирована")
        if key not in self.models:
            raise ModelNotReady("Версия модели недоступна для инференса")
        return self.models[key]

    def list_models(self):
        return [model.info() for model in self.models.values()]
