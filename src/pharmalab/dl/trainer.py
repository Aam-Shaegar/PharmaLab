from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..ml.metrics import calculate_metrics
from .checkpoints import capture_rng, load_checkpoint, restore_rng, save_checkpoint
from .device import synchronize_device
from .early_stopping import EarlyStopping
from .losses import get_loss_function


def _forward(model, features, targets, criterion):
    pred = model(features)
    if pred.shape != targets.shape or pred.ndim != 2 or pred.shape[1] != 1:
        raise ValueError("Прогноз и цель должны иметь одинаковую форму (B, 1)")
    loss = criterion(pred, targets)
    if loss.ndim or not torch.isfinite(loss).item():
        raise FloatingPointError("Неконечная или нескалярная функция потерь")
    return pred, loss


def _tabular_batch(batch, device):
    return batch["features"].to(device), batch["target"].to(device)


def train_one_epoch(model: nn.Module, dataloader, optimizer, criterion, device: torch.device,
                    max_grad_norm: float = 5.0, *, unpack_batch=_tabular_batch) -> dict:
    if not np.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("Порог ограничения градиента должен быть положительным и конечным")
    model.train()
    synchronize_device(device)
    start = perf_counter()
    samples = 0
    loss_sum, absolute_sum = 0., 0.
    norms = []
    for batch in dataloader:
        features, targets = unpack_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        predictions, loss = _forward(model, features, targets, criterion)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        samples += targets.shape[0]
        loss_sum += loss.detach() * targets.shape[0]
        absolute_sum += (predictions.detach() - targets).abs().sum()
        norms.append(norm.detach())
    if not norms:
        raise ValueError("В эпохе нет батчей")
    gradient_norms = torch.stack(norms)
    summary = torch.stack([loss_sum, absolute_sum, gradient_norms.mean(), gradient_norms.max(),
                           (gradient_norms > max_grad_norm).sum()]).cpu().tolist()
    synchronize_device(device)
    return {"loss": summary[0] / samples, "online_mae": summary[1] / samples, "samples_processed": samples,
            "optimizer_steps": len(norms), "mean_gradient_norm": summary[2], "max_gradient_norm": summary[3],
            "gradient_clip_count": int(summary[4]), "epoch_time_seconds": perf_counter() - start}


@torch.inference_mode()
def validate_one_epoch(model: nn.Module, dataloader, criterion, device: torch.device, *, target_by_id=None, unpack_batch=_tabular_batch) -> dict:
    model.eval()
    row_ids, outputs = [], []
    loss_sum = 0.
    for batch in dataloader:
        features, targets = unpack_batch(batch, device)
        pred, loss = _forward(model, features, targets, criterion)
        row_ids.append(batch["row_id"])
        outputs.append(pred[:, 0])
        loss_sum += loss * len(targets)
    if not outputs:
        raise ValueError("Контрольная выборка пуста")
    ids = torch.cat(row_ids).cpu().numpy()
    predictions = torch.cat(outputs).cpu().numpy().astype(np.float64)
    if target_by_id is None:
        dataset = dataloader.dataset
        target_by_id = pd.Series(dataset.original_targets, index=dataset.row_ids.numpy())
    targets = target_by_id.loc[ids].to_numpy(dtype=np.float64)
    return {**calculate_metrics(targets, predictions), "loss": loss_sum.item() / len(ids),
            "row_ids": ids, "predictions": predictions}


def fit_model(model: nn.Module, train_loader, validation_loader, config: dict, device: torch.device, *,
              criterion=None, epochs=None, checkpoint_dir=None, signature=None, resume=False,
              target_by_id=None, epoch_callback=None, train_epoch=None, validate_epoch=None) -> dict:
    train_epoch = train_one_epoch if train_epoch is None else train_epoch
    validate_epoch = validate_one_epoch if validate_epoch is None else validate_epoch
    started_at = perf_counter()
    previous_fit_seconds = 0.
    p = config["optimizer"]
    criterion = get_loss_function(config["loss_function"], config["huber_delta"]) if criterion is None else criterion
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["learning_rate"], betas=tuple(p["betas"]),
                                  eps=p["eps"], weight_decay=p["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["scheduler"]["t_max"],
                                                           eta_min=config["scheduler"]["eta_min"])
    stopper = None if validation_loader is None else EarlyStopping(config["early_stopping"]["patience"],
                                                                    config["early_stopping"]["min_delta"])
    total_epochs = config["training"]["max_epochs"] if epochs is None else epochs
    if type(total_epochs) is not int or total_epochs <= 0:
        raise ValueError("Нужна хотя бы одна эпоха обучения")
    loaders = [train_loader] if validation_loader is None else [train_loader, validation_loader]
    state_path = None if checkpoint_dir is None else Path(checkpoint_dir) / "last_checkpoint.pt"
    identity = {"provenance": signature, "epochs": total_epochs, "device": str(device)}
    history = []
    if state_path is not None and state_path.exists():
        if not resume:
            raise FileExistsError(f"Для продолжения {state_path} укажите --resume")
        state = load_checkpoint(state_path, identity)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if stopper is not None:
            stopper.load_state_dict(state["early_stopping"])
        history = state["history"]
        if len(history) != state["epoch"] or not 0 < len(history) <= total_epochs:
            raise ValueError("История эпох расходится с checkpoint")
        previous_fit_seconds = state["fit_time_seconds"]
        restore_rng(state["rng"], device, loaders)
    if config.get("verbose", False):
        print("Epoch  Train loss    Val MAE         LR  Grad norm", flush=True)
    for epoch in range(len(history) + 1, total_epochs + 1):
        if stopper is not None and stopper.should_stop:
            break
        synchronize_device(device)
        epoch_start = perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train = train_epoch(model, train_loader, optimizer, criterion, device, config["training"]["gradient_clip_norm"])
        val = {}
        if stopper is not None:
            val = validate_epoch(model, validation_loader, criterion, device, target_by_id=target_by_id)
            stopper.step(val["mae"], epoch, model)
        scheduler.step()
        synchronize_device(device)
        history.append({"epoch": epoch, "train_loss": train["loss"], "train_online_mae": train["online_mae"],
                        "validation_loss": val.get("loss"), "validation_mae": val.get("mae"),
                        "validation_rmse": val.get("rmse"), "validation_r2": val.get("r2"), "learning_rate": lr,
                        **{k: train[k] for k in ("mean_gradient_norm", "max_gradient_norm", "gradient_clip_count",
                                                 "samples_processed", "optimizer_steps")},
                        **train.get("throughput", {}), "epoch_time_seconds": perf_counter() - epoch_start})
        if epoch_callback is not None:
            epoch_callback(history[-1])
        if config.get("verbose", False):
            val_mae = f"{val['mae']:.6f}" if val else "—"
            print(f"{epoch:5d}  {train['loss']:10.6f}  {val_mae:>9}  {lr:9.6f}  "
                  f"{train['mean_gradient_norm']:9.4f}", flush=True)
        if state_path is not None:
            save_checkpoint({"signature": identity, "epoch": epoch, "model": model.state_dict(),
                             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                             "early_stopping": None if stopper is None else stopper.state_dict(),
                             "rng": capture_rng(device, loaders), "history": history,
                             "fit_time_seconds": previous_fit_seconds + perf_counter() - started_at}, state_path)
            if stopper is not None and stopper.best_epoch == epoch:
                save_checkpoint(stopper.best_state_dict, state_path.with_name("best_checkpoint.pt"))
    if stopper is not None:
        stopper.restore_best_weights(model)
        if state_path is not None:
            save_checkpoint(stopper.best_state_dict, state_path.with_name("best_checkpoint.pt"))
    model.eval()
    return {"history": history, "best_epoch": None if stopper is None else stopper.best_epoch,
            "fit_time_seconds": previous_fit_seconds + perf_counter() - started_at}
