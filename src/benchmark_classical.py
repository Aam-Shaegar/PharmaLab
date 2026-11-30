import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from pharmalab.ml.cross_validation import build_cv_folds
from pharmalab.ml.development import DevelopmentData, DevelopmentDataset
from pharmalab.ml.model_registry import FEATURE_SETS, experiment_matrix, list_available_models
from pharmalab.schema import PROJECT_ROOT
from pharmalab.split_files import sha256_path


def select_experiments(model: str, features: str, mode: str) -> list:
    if mode == "smoke" and model == features == "all":
        return [("ridge", "descriptors")]
    selected = [(name, rep) for name, rep in experiment_matrix()
                if model in (name, "all") and (features in (rep, "all") or name == model and
                    (rep in ("dummy", "esol") or name == "tanimoto_knn"))]
    if not selected:
        raise ValueError(f"Нет экспериментов для модели {model} и признаков {features}")
    return selected


def _implementation(root):
    sources = [*sorted((root / "src/pharmalab").rglob("*.py")), root / "src/benchmark_classical.py",
               root / "requirements.txt", root / "pyproject.toml"]
    sources = [p for p in sources if not p.name.startswith("report") or p.parent.name != "ml"]
    digest = hashlib.sha256()
    for path in sources:
        name = path.relative_to(root).as_posix().encode()
        digest.update(name + b"\0" + bytes.fromhex(sha256_path(path)))
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--",
                                      *(p.relative_to(root) for p in sources)],
                                     cwd=root, text=True).strip()
    if not commit:
        raise ValueError("Для эксперимента требуется версия исходного кода в Git")
    return commit, digest.hexdigest()


def _smoke_data(data):
    _, unique = np.unique(data.groups, return_index=True)
    rows = np.sort(unique)[:300]
    training, validation = rows[:200], rows[200:]
    if len(validation) < 100:
        raise ValueError("Для быстрой проверки требуется 300 различных структурных групп Train")
    folds = build_cv_folds(data.train_ids[training], data.groups[training])
    return DevelopmentData(data.feature_set, data.X_train[training], data.y_train[training],
                           data.train_ids[training], data.train_smiles[training], data.X_train[validation],
                           data.y_train[validation], data.train_ids[validation], data.train_smiles[validation],
                           data.groups[training], folds)


def _config(path, seed):
    config = json.loads(path.read_bytes())
    policy = {"split_method": "hybrid_scaffold", "device": "cpu", "parallel_experiments": 1, "cv_folds": 3,
              "cv_group_column": "structural_group_id", "primary_metric": "mae",
              "secondary_metrics": ["rmse", "r2", "median_absolute_error", "mean_bias"],
              "scale_descriptors": True, "scale_fingerprints": False, "scale_target": False,
              "use_sample_weights": False, "allow_test_evaluation": False, "feature_sets": list(FEATURE_SETS)}
    if any(type(config.get(k)) is not type(v) or config[k] != v for k, v in policy.items()):
        raise ValueError("Конфигурация нарушает протокол этапа 10")
    if seed is not None:
        config["random_seed"] = seed
    if (type(config["random_seed"]) is not int or not 0 <= config["random_seed"] < 2**32
            or type(config["model_threads"]) is not int or not 1 <= config["model_threads"] <= 4
            or not config["experiment_version"] or set(config["models"]) != set(list_available_models())):
        raise ValueError("Некорректная версия, seed, число потоков или перечень моделей")
    return config


def main(argv=None):
    from pharmalab.ml.trainer import run_experiment

    parser = argparse.ArgumentParser(description="Сравнить классические регрессоры LogS по основной Validation")
    parser.add_argument("--model", default="all", choices=["all", *list_available_models()])
    parser.add_argument("--features", default="all", choices=["all", *FEATURE_SETS, "dummy", "esol"])
    parser.add_argument("--mode", default="smoke", choices=["smoke", "baseline", "tune"])
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/classical_models.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts/classical")
    args = parser.parse_args(argv)
    config = _config(args.config, args.seed)
    matrix = select_experiments(args.model, args.features, args.mode)
    dataset = DevelopmentDataset()
    commit, implementation = _implementation(PROJECT_ROOT)
    versions = {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "catboost", "xgboost", "lightgbm",
                                         "joblib", "threadpoolctl", "pandas", "rdkit", "psutil")}
    versions["python"] = platform.python_version()
    provenance = {**dataset.provenance(), "experiment_version": config["experiment_version"],
                  "split_method": config["split_method"], "random_seed": config["random_seed"],
                  "config_sha256": sha256_path(args.config), "git_commit": commit,
                  "implementation_sha256": implementation, "library_versions": versions,
                  "machine": platform.machine(), "platform": platform.system()}
    if args.mode == "smoke":
        sample = _smoke_data(dataset.get("descriptors"))
        payload = [(sample.train_ids[v].tolist()) for _, v in sample.folds]
        provenance["cv_folds_sha256"] = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    run = args.output_dir.resolve() / f"{args.mode}-{signature}"
    print(f"PharmaLab · {args.mode} · {len(matrix)} конфигураций · Test закрыт", flush=True)
    print(f"Результаты: {run}", flush=True)
    failures = []
    cached = {}
    with threadpool_limits(limits=config["model_threads"]):
        for i, (name, features) in enumerate(matrix, start=1):
            if features not in cached:
                data = dataset.get(features)
                cached[features] = _smoke_data(data) if args.mode == "smoke" else data
            data = cached[features]
            print(f"[{i}/{len(matrix)}] {name} / {features}", flush=True)
            try:
                row = run_experiment(name, data, config=config, provenance=provenance,
                                     output_dir=run / name / features, mode=args.mode, resume=args.resume)
            except Exception as exc:
                failures.append((name, features, str(exc)))
                print(f"Ошибка {name} / {features}: {exc}", flush=True)
                continue
            print(f"Validation MAE {row['validation_mae']:.4f}, RMSE {row['validation_rmse']:.4f}, "
                  f"обучение {row['fit_time_seconds']:.2f} с", flush=True)
    if failures:
        raise SystemExit(f"Не завершено конфигураций: {len(failures)}. См. журналы в {run}")
    if len(matrix) == len(experiment_matrix()) and args.mode == "tune":
        from pharmalab.ml.report import write_classical_report
        reports = PROJECT_ROOT / "reports/classical" if args.output_dir.resolve() == PROJECT_ROOT / "artifacts/classical" else run / "reports"
        write_classical_report(run, reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
