import json
from importlib.metadata import version
from pathlib import Path

from rdkit import rdBase

from ..features import FEATURE_NAMES
from ..fingerprints import MORGAN_CONFIG
from ..split_files import sha256_path
from .adapters.classical import ClassicalPredictor
from .adapters.ensemble import EnsemblePredictor
from .contracts import PROPERTY, TARGET
from .errors import InvalidRelease


def read(path):
    return json.loads(path.read_bytes())


def verify_release(root, entry):
    relative = Path(entry["directory"])
    expected = Path("aqueous-solubility") / entry["model_id"] / entry["version"]
    if relative != expected or relative.is_absolute() or ".." in relative.parts:
        raise InvalidRelease("Неверный путь к релизу")
    folder = root / relative
    if folder.resolve() != root / relative or not folder.is_dir():
        raise InvalidRelease("Каталог опубликованной модели недоступен")
    path = folder / "manifest.json"
    if path.is_symlink() or sha256_path(path) != entry["manifest_sha256"]:
        raise InvalidRelease("Контрольная сумма манифеста модели не совпадает")
    manifest = read(path)
    if (
        manifest["model_id"] != entry["model_id"]
        or manifest["model_version"] != entry["version"]
        or manifest["property_id"] != PROPERTY
        or manifest["target"] != TARGET
        or manifest["feature_schema_version"] != "1.0"
        or manifest["manifest_version"] != "1.0"
        or manifest["training_scope"] != "train_only"
        or manifest["rdkit_version"] != rdBase.rdkitVersion
    ):
        raise InvalidRelease("Несовместимые версия, свойство или схема модели")
    for package, trained in manifest["runtime_versions"].items():
        if version(package).split("+")[0] != trained:
            raise InvalidRelease(f"Несовместимая версия {package}")
    for child in folder.rglob("*"):
        if child.is_symlink():
            raise InvalidRelease("Символические ссылки в релизе запрещены")
    files = {
        f.relative_to(folder).as_posix()
        for f in folder.rglob("*")
        if f.is_file() and f != path
    }
    if files != set(manifest["files"]):
        raise InvalidRelease("Состав файлов релиза изменился")
    for filename, digest in manifest["files"].items():
        if sha256_path(folder / filename) != digest:
            raise InvalidRelease(f"Неверная контрольная сумма {filename}")
    schema = read(folder / "feature_schema.json")
    if (
        schema.get("version") != manifest["feature_schema_version"]
        or schema.get("descriptors") != list(FEATURE_NAMES)
        or schema.get("fingerprint") != dict(MORGAN_CONFIG)
    ):
        raise InvalidRelease(
            "Схема признаков релиза отличается от установленного кодировщика"
        )
    return folder, manifest


def load_adapter(folder, family, feature_set):
    if family == "mlp":
        from .adapters.mlp import MLPPredictor

        return MLPPredictor(folder, feature_set)
    if family == "gnn":
        from .adapters.gnn import GNNPredictor

        return GNNPredictor(folder)
    if family == "ensemble":
        return EnsemblePredictor(
            [
                (
                    m["id"],
                    m["weight"],
                    load_adapter(
                        folder / "members" / m["id"], m["family"], m["feature_set"]
                    ),
                )
                for m in read(folder / "ensemble.json")
            ]
        )
    if family in ("tree", "baseline", "distance_kernel"):
        return ClassicalPredictor(folder, feature_set)
    raise InvalidRelease(f"Неподдерживаемое семейство моделей {family}")
