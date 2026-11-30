from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .checkpoints import atomic_path
from .dataset import MolecularDataset, create_dataloader
from .device import get_device_info, resolve_device
from .losses import get_loss_function
from .models.mlp import MolecularMLP
from .preprocessing import fit_preprocessor, transform_features
from .reproducibility import set_global_seed
from .trainer import train_one_epoch, validate_one_epoch


def choose_device(measurements: pd.DataFrame) -> str:
    good = measurements.loc[measurements.status.eq("success")]
    cpu = good.loc[good.device.eq("cpu")].set_index("repeat")
    mps = good.loc[good.device.eq("mps")].set_index("repeat")
    if len(cpu) != 3 or set(cpu.index) != {1, 2, 3}:
        raise RuntimeError("Не завершены три контрольных измерения на CPU")
    if len(mps) != 3 or set(mps.index) != set(cpu.index):
        return "cpu"
    speedup = cpu.median_epoch_seconds / mps.median_epoch_seconds
    mae_gap = abs(mps.validation_mae.median() - cpu.validation_mae.median())
    loss_gap = abs(mps.train_loss.median() - cpu.train_loss.median())
    comparable = mae_gap <= max(.1, .1 * cpu.validation_mae.median()) and loss_gap <= .2 * cpu.train_loss.median()
    return "mps" if (speedup >= 1.2).all() and comparable else "cpu"


def benchmark_devices(source, config: dict, output: Path, signature: dict) -> str:
    x, y, ids = source.training_arrays("combined")
    train, valid = source.folds[0]
    scaler = fit_preprocessor(x[train], "combined")
    a = MolecularDataset(transform_features(x[train], scaler), y[train], ids[train])
    b = MolecularDataset(transform_features(x[valid], scaler), y[valid], ids[valid])
    seed = config["seed"]
    results = []
    for name in ("cpu", "mps"):
        if name == "mps" and not torch.backends.mps.is_available():
            results.append({"device": name, "repeat": 0, "status": "unavailable",
                            "error": "torch.backends.mps.is_available() = False"})
            continue
        device = resolve_device(name)
        for repeat in range(1, 4):
            record = {"device": name, "repeat": repeat, "error": ""}
            try:
                set_global_seed(seed, config["deterministic"])
                model = MolecularMLP(x.shape[1], config["architectures"]["medium"], config["dropout"]).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=config["optimizer"]["learning_rate"],
                                              weight_decay=config["optimizer"]["weight_decay"],
                                              betas=tuple(config["optimizer"]["betas"]), eps=config["optimizer"]["eps"])
                schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=config["scheduler"]["t_max"], eta_min=config["scheduler"]["eta_min"])
                criterion = get_loss_function("mse")
                train_loader = create_dataloader(a, config["training"]["batch_size"], True, seed)
                eval_loader = create_dataloader(b, config["training"]["evaluation_batch_size"], False, seed)
                durations = []
                for epoch in range(10):
                    result = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                             config["training"]["gradient_clip_norm"])
                    schedule.step()
                    if epoch >= 2:
                        durations.append(result["epoch_time_seconds"])
                evaluated = validate_one_epoch(model, eval_loader, criterion, device)
                median = float(np.median(durations))
                record.update(status="success", median_epoch_seconds=median, samples_per_second=len(a) / median,
                              train_loss=result["loss"], validation_mae=evaluated["mae"])
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                record.update(status="error", error=str(exc))
            results.append(record)
    table = pd.DataFrame(results).assign(**signature, seed=seed, mps_built=torch.backends.mps.is_built(),
                                         mps_available=torch.backends.mps.is_available())
    selected = ""
    try:
        selected = choose_device(table)
    finally:
        table["selected_device"] = selected
        with atomic_path(output) as draft:
            table.to_csv(draft, index=False)
    return selected


def device_signature(source, config_sha256):
    info = get_device_info(torch.device("cpu"))
    return {"config_sha256": config_sha256, "cv_folds_sha256": source.provenance["cv_folds_sha256"],
            "features_sha256": source.provenance["features_sha256"], "torch_version": info["torch_version"],
            "architecture": info["architecture"], "system": info["system"]}


def measured_device(path, signature, seed):
    table = pd.read_csv(path)
    for key, expected in {**signature, "seed": seed}.items():
        if not table[key].eq(expected).all():
            raise ValueError("Изменились условия сравнения устройств. Повторите --mode device-benchmark")
    chosen = choose_device(table)
    if not table.selected_device.eq(chosen).all():
        raise ValueError("Выбор устройства расходится с результатами измерений")
    return chosen
