import json
import re
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from ..dl.source import ExperimentSource
from ..features import FEATURE_NAMES
from ..fingerprints import MORGAN_CONFIG
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path
from .contracts import (
    MAX_ATOMS,
    MAX_BYTES,
    PROPERTY,
    RELEASE_PATH,
    TARGET,
    TRUST_FILE,
    VERSION,
)
from .errors import InvalidRelease


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )


def slug(value):
    return re.sub("[:_]", "-", value)


def checked(path, expected):
    if not path.is_file() or path.is_symlink() or sha256_path(path) != expected:
        raise InvalidRelease(f"Контрольная сумма файла не совпадает: {path.name}")
    return path


def payload(folder):
    return {
        p.relative_to(folder).as_posix(): sha256_path(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }


def copy_weights(source, destination, hashes, family, name):
    destination.mkdir(parents=True, exist_ok=True)
    names = ["metadata.json"]
    if family in ("mlp", "gnn"):
        names.extend(["model.pt", "model_config.json"])
        if family == "mlp":
            names.append("preprocessor.joblib")
        else:
            names.append("graph_feature_schema.json")
            if name == "hybrid":
                names.append("scaler.joblib")
    else:
        names.append("model.joblib")
    for filename in names:
        original = source / filename
        shutil.copyfile(checked(original, hashes[original]), destination / filename)
    if name == "xgboost":
        from ..ml.artifacts import load_model

        pipeline = load_model(destination)
        if pipeline.steps[0][1] != "passthrough" or len(pipeline.steps) != 2:
            raise InvalidRelease("Неизвестная предобработка XGBoost")
        booster = pipeline.steps[1][1].get_booster()
        if booster.attr("best_iteration") is not None:
            raise InvalidRelease(
                "Для ранней остановки требуется явная граница деревьев"
            )
        (destination / "booster.json").write_bytes(booster.save_raw(raw_format="json"))


def package_model(root, candidate, folder):
    original = root / candidate["model_dir"]
    hashes = {(root / k).resolve(): v for k, v in candidate["sha256"].items()}
    family = candidate["family"]
    name = candidate["id"].split(":")[1]
    if family != "ensemble":
        copy_weights(original, folder, hashes, family, name)
        return
    refs = read(
        checked(
            original / "model_references.json",
            hashes[original / "model_references.json"],
        )
    )
    weights = read(
        checked(original / "weights.json", hashes[original / "weights.json"])
    )
    if weights["model_ids"] != [m["model_id"] for m in refs]:
        raise InvalidRelease("Состав ансамбля расходится с таблицей весов")
    members = []
    for member, weight in zip(refs, weights["weights"], strict=True):
        key = slug(member["model_id"])
        path = (original / member["directory"]).resolve()
        for filename, digest in member["sha256"].items():
            if hashes[path / filename] != digest:
                raise InvalidRelease(
                    "Источник модели ансамбля не совпадает с зафиксированной версией"
                )
        copy_weights(
            path,
            folder / "members" / key,
            hashes,
            member["model_family"],
            member["model_name"],
        )
        members.append(
            {
                "id": key,
                "weight": weight,
                "family": member["model_family"],
                "feature_set": member["feature_set"],
                "name": member["model_name"],
            }
        )
    write(folder / "ensemble.json", members)


def reference_file(source, destination):
    bits, logs, ids = source.training_arrays("morgan")
    desc, _, _ = source.training_arrays("descriptors")
    smiles = source.rows["train"].loc[ids, "canonical_smiles"].to_numpy(dtype=str)
    molecules = [Chem.MolFromSmiles(s) for s in smiles]
    counts = [mol.GetNumAtoms() for mol in molecules]
    lengths = [len(s.encode()) for s in smiles]
    fragments = [len(Chem.GetMolFrags(mol)) for mol in molecules]
    domain = {
        "rows": len(ids),
        "max_smiles_bytes": max(lengths),
        "max_explicit_atoms": max(counts),
        "outside_serving_limits": sum(
            b > MAX_BYTES or n > MAX_ATOMS for b, n in zip(lengths, counts)
        ),
    }
    desc = pd.DataFrame(desc, columns=FEATURE_NAMES)
    distributions = {
        n: np.quantile(desc[n], [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist()
        for n in ("MolWt", "MolLogP", "TPSA", "HeavyAtomCount")
    }
    distributions["fragment_count"] = np.quantile(
        fragments, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    ).tolist()
    np.savez_compressed(
        destination,
        row_ids=ids,
        smiles=smiles,
        measured_logs=logs,
        fingerprints=np.packbits(bits.astype(bool), axis=1),
    )
    return {
        "partition": "train",
        **domain,
        "quantiles": [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1],
        "feature_quantiles": distributions,
    }


def build_releases(
    root=PROJECT_ROOT, output=RELEASE_PATH, trust_file=TRUST_FILE, write_lock=False
):
    root, output, trust_file = (
        Path(root).resolve(),
        Path(output).resolve(),
        Path(trust_file),
    )
    frozen = read(root / "configs/final_evaluation.json")
    if frozen["training_scope"] != "train_only" or frozen["allow_test_based_selection"]:
        raise InvalidRelease("История выбора модели не соответствует протоколу")
    for name, digest in frozen["inputs_sha256"].items():
        checked(root / name, digest)
    calibration = read(root / "artifacts/final/calibration.json")
    leaderboard = pd.read_csv(root / "reports/final/test_leaderboard.csv").set_index(
        "model_id"
    )
    source = ExperimentSource(root)
    commit = subprocess.check_output(
        ["git", "rev-list", "-1", "HEAD", "--", "configs/final_evaluation.json"],
        cwd=root,
        text=True,
    ).strip()
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise InvalidRelease("Неизвестен коммит зафиксированного протокола оценки")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        reference = stage / "reference_molecules.npz"
        domain = reference_file(source, reference)
        catalog = {"schema_version": "1.0", "models": []}
        for c in frozen["candidate_artifacts"]:
            key = slug(c["id"])
            path = Path("aqueous-solubility") / key / VERSION
            folder = stage / path
            folder.mkdir(parents=True)
            package_model(root, c, folder)
            shutil.copyfile(reference, folder / reference.name)
            write(folder / "reference_profile.json", domain)
            result = leaderboard.loc[c["id"]]
            metrics = {f"test_{k}": float(result[k]) for k in ("mae", "rmse", "r2")}
            metrics["validation_mae"] = float(c["validation_mae"])
            write(folder / "metrics.json", metrics)
            if c["id"] in calibration:
                write(folder / "calibration.json", calibration[c["id"]])
            schema = {
                "version": "1.0",
                "descriptors": list(FEATURE_NAMES),
                "fingerprint": dict(MORGAN_CONFIG),
            }
            if c["family"] == "gnn":
                schema["graph"] = read(folder / "graph_feature_schema.json")
            write(folder / "feature_schema.json", schema)
            family = c["family"]
            state = "ACTIVE" if c["id"] == frozen["primary_model"] else "AVAILABLE"
            feature_set = c.get(
                "feature_set", "graph+descriptors" if "hybrid" in key else "graph"
            )
            card = (
                f"# {key} {VERSION}\n\nВодная растворимость, log₁₀(моль/л). Подготовка и обучение "
                f"на Train AqSolDB, валидация по структурным группам hybrid_scaffold. "
                f"Зафиксированная роль — {', '.join(c['roles'])}.\n\n"
                f"Validation MAE {metrics['validation_mae']:.4f}. На 998 соединениях независимого Test "
                f"MAE {metrics['test_mae']:.4f}, RMSE {metrics['test_rmse']:.4f}, R² {metrics['test_r2']:.4f}. "
                "Различия условий измерений, pH и твёрдой формы ограничивают точность. "
                "Для незнакомых структур ошибки могут превышать оценку на Test. "
                "Результат требует экспериментальной проверки.\n"
            )
            (folder / "model_card.md").write_text(card)
            checksums = payload(folder)
            (folder / "checksums.sha256").write_text(
                "".join(f"{h}  {n}\n" for n, h in checksums.items())
            )
            manifest = {
                "manifest_version": "1.0",
                "model_id": key,
                "model_version": VERSION,
                "property_id": PROPERTY,
                "target": TARGET,
                "prediction_type": "regression",
                "feature_schema_version": "1.0",
                "runtime": family,
                "artifact_format": "pharmalab-cpu-v1",
                "feature_set": feature_set,
                "training_scope": "train_only",
                "research_model_id": c["id"],
                "source_git_commit": commit,
                **source.provenance,
                "rdkit_version": rdBase.rdkitVersion,
                "runtime_versions": {
                    n: version(n).split("+")[0]
                    for n in (
                        "numpy",
                        "rdkit",
                        "scikit-learn",
                        "torch",
                        "torch-geometric",
                        "xgboost",
                    )
                },
                "evaluation": metrics,
                "capabilities": {
                    "single_prediction": True,
                    "batch_prediction": True,
                    "similarity_search": True,
                    "prediction_interval": c["id"] in calibration,
                    "explainability": family in ("ensemble", "gnn"),
                },
                "files": payload(folder),
            }
            write(folder / "manifest.json", manifest)
            catalog["models"].append(
                {
                    "model_id": key,
                    "version": VERSION,
                    "state": state,
                    "directory": str(path),
                    "manifest_sha256": sha256_path(folder / "manifest.json"),
                }
            )
        if not write_lock and read(trust_file) != catalog:
            raise InvalidRelease("Доверенный список расходится с полученными релизами")
        for entry in catalog["models"]:
            path = Path(entry["directory"])
            existing = output / path
            if existing.exists():
                checked(existing / "manifest.json", entry["manifest_sha256"])
                if payload(existing) != read(existing / "manifest.json")["files"]:
                    raise InvalidRelease(
                        "Содержимое каталога опубликованной версии изменилось"
                    )
            else:
                existing.parent.mkdir(parents=True, exist_ok=True)
                (stage / path).rename(existing)
        if write_lock:
            write(trust_file, catalog)
        return catalog
