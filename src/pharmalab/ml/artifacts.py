import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from ..split_files import sha256_path, verified_file


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_model(model, metadata: dict, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        draft = Path(temp)
        joblib.dump(model, draft / "model.joblib", compress=3)
        info = {**metadata, "model_sha256": sha256_path(draft / "model.joblib")}
        write_json(draft / "metadata.json", info)
        for name in ("model.joblib", "metadata.json"):
            (draft / name).replace(output / name)


def load_model(artifact_path: str | Path):
    path = Path(artifact_path)
    if path.is_dir():
        path = path / "model.joblib"
    metadata = json.loads(path.with_name("metadata.json").read_bytes())
    with verified_file(path, metadata["model_sha256"]) as stream:
        return joblib.load(stream)
