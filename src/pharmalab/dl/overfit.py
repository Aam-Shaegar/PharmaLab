import numpy as np
import torch

from .dataset import MolecularDataset, create_dataloader
from .losses import get_loss_function
from .models.mlp import MolecularMLP
from .preprocessing import fit_preprocessor, transform_features
from .reproducibility import set_global_seed


def _memorize(X, y, row_ids, hidden_dims, updates):
    from .trainer import train_one_epoch

    set_global_seed(42)
    ds = MolecularDataset(X, y, row_ids)
    loader = create_dataloader(ds, batch_size=len(ds), shuffle=False, seed=42)
    model = MolecularMLP(X.shape[1], hidden_dims, dropout=0)
    first_weights = next(model.parameters()).detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
    criterion = get_loss_function("mse")
    with torch.no_grad():
        model.eval()
        initial_mae = (model(ds.features) - ds.targets).abs().mean().item()
    first_gradient = None
    for _ in range(updates):
        state = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"))
        if not np.isfinite(state["loss"]) or state["samples_processed"] != len(ds) or state["optimizer_steps"] != 1:
            raise RuntimeError("Нарушен контроль обучения на одном батче")
        if first_gradient is None:
            first_gradient = state["max_gradient_norm"]
    model.eval()
    with torch.no_grad():
        errors = model(ds.features).flatten().double().numpy() - ds.original_targets
    if not first_gradient or torch.equal(first_weights, next(model.parameters())) or not np.isfinite(errors).all():
        raise RuntimeError("Проверка обновления параметров на одном батче не пройдена")
    _, distinct = np.unique(X, axis=0, return_inverse=True)
    labels = ds.original_targets
    minimum_error = np.abs(labels - np.array([np.median(labels[distinct == i]) for i in distinct])).mean()
    return {"samples": len(ds), "updates": updates, "initial_mae": initial_mae, "final_mae": float(np.abs(errors).mean()),
            "max_absolute_error": float(np.abs(errors).max()), "first_gradient_norm": first_gradient,
            "distinct_feature_vectors": int(np.unique(distinct).size),
            "minimum_mae_from_identical_features": float(minimum_error), "row_ids": np.asarray(row_ids).tolist()}


def synthetic_overfit() -> dict:
    X = np.random.default_rng(42).standard_normal((16, 17))
    y = 2 * X[:, 0] - 1.5 * X[:, 1] + 0.5
    result = _memorize(X, y, np.arange(len(X)), [64, 32], 500)
    if result["final_mae"] > 0.05:
        raise RuntimeError("Контрольная MAE на искусственном батче превысила 0,05")
    return result


def real_overfit(X_train: np.ndarray, y_train: np.ndarray, train_ids: np.ndarray) -> dict:
    ids = np.asarray(train_ids)
    if len(ids) < 32:
        raise ValueError("Для проверки требуется не менее 32 молекул Train")
    order = np.argsort(ids)
    rows = order[np.random.default_rng(42).choice(len(ids), size=32, replace=False)]
    X = X_train[rows]
    X = transform_features(X, fit_preprocessor(X, "descriptors"))
    return _memorize(X, y_train[rows], ids[rows], [128, 64, 32], 1000)
