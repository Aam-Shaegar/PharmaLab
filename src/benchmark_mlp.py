import argparse
import fcntl
import hashlib
import io
import json
import subprocess
from pathlib import Path

import torch
from rdkit import rdBase

from pharmalab.dl.checkpoints import atomic_path
from pharmalab.dl.device import resolve_device
from pharmalab.dl.device_benchmark import benchmark_devices, device_signature, measured_device
from pharmalab.dl.experiment import run_cross_validation, run_final, select_loss_function
from pharmalab.dl.models.mlp import MolecularMLP
from pharmalab.dl.overfit import real_overfit, synthetic_overfit
from pharmalab.dl.preprocessing import fit_preprocessor, transform_features
from pharmalab.dl.reproducibility import set_global_seed
from pharmalab.dl.source import ExperimentSource
from pharmalab.schema import PROJECT_ROOT
from pharmalab.split_files import sha256_path


CONFIG = PROJECT_ROOT / "configs/mlp.json"
ARTIFACTS = PROJECT_ROOT / "artifacts/mlp"
ARCHITECTURES = ("small", "medium", "large")
FEATURES = ("descriptors", "morgan", "combined")
LOSSES = ("mse", "huber")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Обучение MLP для прогнозирования водной растворимости")
    for name, choices in (("architecture", ARCHITECTURES), ("features", FEATURES), ("loss", LOSSES)):
        parser.add_argument("--" + name, choices=(*choices, "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "mps", "auto"))
    parser.add_argument("--mode", choices=("smoke", "device-benchmark", "cv", "full"), default="smoke")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "full" and args.loss != "all":
        parser.error("Полное обучение требует сравнения MSE и Huber. Для одной функции потерь укажите --mode cv")
    return args


def read_policy(path):
    config = json.loads(path.read_bytes())
    fixed = {"split_method": "hybrid_scaffold", "dtype": "float32", "activation": "relu", "batch_norm": False,
             "hidden_initialization": "kaiming_normal", "output_initialization": "xavier_normal",
             "bias_initialization": "zeros", "feature_sets": list(FEATURES), "loss_functions": list(LOSSES),
             "cv_folds": 3, "allow_test_evaluation": False}
    if any(config[name] != value for name, value in fixed.items()) or config["allow_test_evaluation"] is not False:
        raise ValueError("Конфигурация расходится с протоколом выбора данных, архитектуры или обучения")
    if (set(config["architectures"]) != set(ARCHITECTURES) or config["optimizer"]["name"] != "adamw"
            or config["scheduler"]["name"] != "cosine_annealing" or config["training"]["num_workers"] != 0
            or config["training"]["mixed_precision"] or config["early_stopping"]["monitor"] != "mae"
            or config["early_stopping"]["mode"] != "min"):
        raise ValueError("Неподдерживаемые параметры обучения")
    return config


def training_version():
    directory = PROJECT_ROOT / "src/pharmalab"
    files = [p for p in (directory / "dl").rglob("*.py") if not p.name.startswith("report")]
    files += [directory / name for name in ("dataset.py", "split_files.py", "schema.py", "ml/metrics.py",
                                            "ml/preprocessing.py", "ml/cross_validation.py", "ml/evaluator.py",
                                            "ml/development.py")]
    files += [Path(__file__).resolve(), CONFIG, PROJECT_ROOT / "requirements.txt"]
    paths = [str(p.relative_to(PROJECT_ROOT)) for p in sorted(files)]
    digest = hashlib.sha256()
    for name in paths:
        digest.update(name.encode() + b"\0" + (PROJECT_ROOT / name).read_bytes() + b"\0")
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", *paths], cwd=PROJECT_ROOT, text=True).strip()
    return {"implementation_sha256": digest.hexdigest(), "git_commit": commit}


def write_json(path, data):
    with atomic_path(path) as draft:
        draft.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def smoke(source, config, device):
    x, y, ids = source.training_arrays("descriptors")
    artificial = synthetic_overfit()
    real = real_overfit(x, y, ids)
    set_global_seed(config["seed"], config["deterministic"])
    sample = x[:16]
    values = torch.from_numpy(transform_features(sample, fit_preprocessor(sample, "descriptors"))).to(device)
    targets = torch.as_tensor(y[:len(sample)], dtype=torch.float32, device=device).reshape(-1, 1)
    model = MolecularMLP(17, config["architectures"]["small"], config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["optimizer"]["learning_rate"])
    initial = model.output.weight.detach().clone()
    torch.nn.functional.mse_loss(model(values), targets).backward()
    optimizer.step()
    if torch.equal(initial, model.output.weight):
        raise RuntimeError("Шаг оптимизатора не изменил веса")
    model.eval()
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = MolecularMLP(17, config["architectures"]["small"], config["dropout"]).to(device).eval()
    restored.load_state_dict(torch.load(stream, map_location=device, weights_only=True))
    with torch.inference_mode():
        values_after = restored(values)
        if not torch.isfinite(values_after).all() or not torch.equal(model(values), values_after):
            raise RuntimeError("Сохранение и загрузка модели изменили прогнозы")
    return {"synthetic": artificial, "real": real, "round_trip": True, "device": str(device), "test_evaluated": False}


def selected(value, choices):
    return choices if value == "all" else (value,)


def train_matrix(args, source, config, run_dir, provenance):
    candidates = {}
    failures = []
    training = {f: source.train(f) for f in selected(args.features, FEATURES)}
    base = {**config, "run_dir": run_dir, "provenance": provenance, "resume": args.resume, "verbose": True}
    for arch in selected(args.architecture, ARCHITECTURES):
        for feat, data in training.items():
            cfg = {**base, "train": data, "architecture": arch, "feature_set": feat}
            scores = []
            for loss in selected(args.loss, LOSSES):
                print(f"CV {arch} / {feat} / {loss} | {data.X.shape[1]} features | {config['device']} | AdamW", flush=True)
                try:
                    scores.append(run_cross_validation({**cfg, "loss_function": loss}))
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    failures.append({"architecture": arch, "features": feat, "loss": loss, "phase": "cv", "error": str(exc)})
                    print(f"Ошибка CV: {exc}", flush=True)
            if len(scores) == len(LOSSES):
                candidates[arch, feat] = select_loss_function(scores)
    if args.mode == "full":
        for (arch, feat), winner in candidates.items():
            cfg = {**base, "train": training[feat], "architecture": arch, "feature_set": feat,
                   "loss_function": winner["loss_function"]}
            print(f"Refit {arch} / {feat} / {winner['loss_function']} | {winner['refit_epochs']} epochs", flush=True)
            try:
                result = run_final(cfg, winner, lambda: source.validation(feat))
                print(f"Validation MAE {result['validation_mae']:.6f}", flush=True)
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                failures.append({"architecture": arch, "features": feat, "phase": "final", "error": str(exc)})
                print(f"Ошибка финального обучения: {exc}", flush=True)
    if failures:
        write_json(run_dir / "failures.json", failures)
        raise RuntimeError(f"Не завершены {len(failures)} экспериментов. См. {run_dir / 'failures.json'}")
    if args.architecture == args.features == args.loss == "all" and args.mode == "full":
        (run_dir / "failures.json").unlink(missing_ok=True)


def main(argv=None):
    args = parse_args(argv)
    config = read_policy(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    torch.set_num_threads(config["cpu_threads"])
    source = ExperimentSource()
    config_hash = sha256_path(args.config)
    signature = device_signature(source, config_hash)
    output = args.output_dir.resolve()
    reports = PROJECT_ROOT / "reports/mlp" if output == ARTIFACTS else output / "reports"
    device_path = reports / "device_benchmark.csv"
    requested = args.device or config["device"]
    if args.mode == "device-benchmark" or requested == "auto" and not device_path.exists():
        choice = benchmark_devices(source, config, device_path, signature)
        print(f"Устройство по результатам сравнения: {choice}", flush=True)
        if args.mode == "device-benchmark":
            return
    if requested == "auto":
        requested = measured_device(device_path, signature, config["seed"])
    device = resolve_device(requested)
    config["device"] = str(device)
    print("PHARMALAB DEEP LEARNING BENCHMARK\nTEST: LOCKED", flush=True)
    if args.mode in ("full", "smoke"):
        checks = smoke(source, config, device)
        write_json(reports / "smoke.json", checks)
        print(f"Overfit MAE: synthetic {checks['synthetic']['final_mae']:.8f}, real {checks['real']['final_mae']:.6f}", flush=True)
        if args.mode == "smoke":
            return
    provenance = {**source.provenance, **training_version(), "config_sha256": config_hash,
                  "rdkit_version": rdBase.rdkitVersion, "torch_version": str(torch.__version__)}
    identity = {**provenance, "seed": config["seed"], "device": str(device)}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    run_dir = output / f"mlp-{key[:16]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(run_dir / "run.json", identity)
        print(f"Результаты: {run_dir}", flush=True)
        train_matrix(args, source, config, run_dir, provenance)
        if args.mode == "full" and args.architecture == args.features == "all":
            from pharmalab.dl.report import write_mlp_report
            write_mlp_report(run_dir, reports, root=PROJECT_ROOT)
    print("TEST: LOCKED", flush=True)


if __name__ == "__main__":
    main()
