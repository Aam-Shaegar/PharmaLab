import argparse
import json
import re
from pathlib import Path

from pharmalab.serving.contracts import TRUST_FILE, VERSION
from pharmalab.serving.release import slug


def check_catalog(models=None):
    root = Path(TRUST_FILE).resolve().parents[3]
    protocol = json.loads((root / "configs/final_evaluation.json").read_bytes())
    allowed = json.loads(TRUST_FILE.read_bytes())
    candidates = {slug(c["id"]): c for c in protocol["candidate_artifacts"]}
    active = slug(protocol["primary_model"])
    if allowed["schema_version"] != "1.0" or len(allowed["models"]) != len(candidates):
        raise ValueError("Invalid catalog size or schema version")
    published = {entry["model_id"]: entry for entry in allowed["models"]}
    if published.keys() != candidates.keys():
        raise ValueError("Catalog differs from the frozen evaluation protocol")
    for model_id, entry in published.items():
        if (
            entry["directory"] != f"aqueous-solubility/{model_id}/{VERSION}"
            or entry["version"] != VERSION
            or entry["state"] != ("ACTIVE" if model_id == active else "AVAILABLE")
            or not re.fullmatch(r"[a-f0-9]{64}", entry["manifest_sha256"])
        ):
            raise ValueError(f"Invalid release entry for {model_id}")
    if models is not None:
        from pharmalab.serving.model_registry import RuntimeModelRegistry

        registry = RuntimeModelRegistry(models)
        for key, candidate in candidates.items():
            manifest = registry.get_model(key, VERSION).manifest
            if (
                manifest["research_model_id"] != candidate["id"]
                or manifest["evaluation"]["validation_mae"]
                != candidate["validation_mae"]
            ):
                raise ValueError(f"Release differs from the research record for {key}")
    print(f"{len(candidates)} frozen versions verified, active model {active}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path)
    check_catalog(parser.parse_args().models)
