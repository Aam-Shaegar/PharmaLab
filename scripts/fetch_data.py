import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


MANIFEST_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "manifest.json"


def verify(path: Path, manifest: dict) -> None:
    with path.open("rb") as source:
        valid_size = os.fstat(source.fileno()).st_size == manifest["size_bytes"]
        if valid_size and hashlib.file_digest(source, "sha256").hexdigest() == manifest["sha256"]:
            return
    raise ValueError("CSV не совпадает с оригиналом AqSolDB по размеру или SHA-256.")


def fetch(destination: Path | None = None) -> Path:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if destination is None:
        destination = MANIFEST_PATH.with_name(manifest["filename"])
    if destination.exists():
        verify(destination, manifest)
        return destination

    request = Request(manifest["download_url"], headers={"User-Agent": "PharmaLab/1.0"})
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=destination.parent, delete=False)
    temp_path = Path(output.name)
    try:
        with output:
            with urlopen(request, timeout=60) as response:
                output.write(response.read(manifest["size_bytes"] + 1))
        verify(temp_path, manifest)
        try:
            os.link(temp_path, destination)
        except FileExistsError:
            verify(destination, manifest)
    finally:
        temp_path.unlink(missing_ok=True)
    return destination


if __name__ == "__main__":
    try:
        path = fetch()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Ошибка при получении AqSolDB: {exc}")
    print(f"SHA-256 подтверждён для {path.name}")
