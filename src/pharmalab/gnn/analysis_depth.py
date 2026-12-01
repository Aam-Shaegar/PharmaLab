import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from torch.nn.functional import huber_loss

from .dataset import MolecularGraphDataset, create_dataloader


def layer_geometry(states, batch):
    start, end = batch.edge_index
    bonds = start < end
    u, v = start[bonds], end[bonds]
    norms = torch.linalg.vector_norm(states, dim=1)
    valid = (norms[u] > 0) & (norms[v] > 0)
    cosine = (states[u[valid]] * states[v[valid]]).sum(dim=1) / norms[u[valid]] / norms[v[valid]]
    bond_group = batch.batch[u[valid]]
    count = torch.bincount(bond_group, minlength=batch.num_graphs)
    sums = torch.zeros(batch.num_graphs, dtype=torch.float64, device=states.device)
    sums.index_add_(0, bond_group, cosine.double())
    connected = count > 0
    pair_distances = []
    variances = []
    offsets = batch.ptr.tolist()
    for left, right in zip(offsets[:-1], offsets[1:], strict=True):
        atoms = states[left:right]
        variances.append(atoms.var(dim=0, correction=0).mean())
        if len(atoms) > 1:
            pair_distances.append(torch.pdist(atoms).mean())
    return {
        "molecules": batch.num_graphs,
        "valid_bonds": int(valid.sum()),
        "zero_norm_bonds": int((~valid).sum()),
        "molecules_with_valid_bonds": int(connected.sum()),
        "molecules_with_pairs": len(pair_distances),
        "cosine_sum": float((sums[connected] / count[connected]).sum()),
        "distance_sum": float(torch.stack(pair_distances).double().sum()) if pair_distances else 0.0,
        "variance_sum": float(torch.stack(variances).double().sum()),
    }


def diagnose_layers(model, loader):
    model.eval()
    model.zero_grad(set_to_none=True)
    layers = model.layer_modules()
    accumulated = [{"activation_gradient_squared": 0.0} for _ in layers]
    captured = []

    def capture_state(module, args, state):
        state.retain_grad()
        captured.append(state)

    handles = [module.register_forward_hook(capture_state) for module in dict.fromkeys(group[-1] for group in layers)]
    try:
        for batch in loader:
            captured.clear()
            prediction = model(batch)
            loss = huber_loss(prediction, batch.y, reduction="sum", delta=1.0)
            loss.backward()
            with torch.no_grad():
                for record, state in zip(accumulated, captured, strict=True):
                    record["activation_gradient_squared"] += float(state.grad.double().square().sum())
                    for name, value in layer_geometry(state, batch).items():
                        record[name] = record.get(name, 0) + value
    finally:
        for handle in handles:
            handle.remove()
    for record, modules in zip(accumulated, layers, strict=True):
        n = record["molecules"]
        params = {p for module in modules for p in module.parameters() if p.grad is not None}
        record["gradient_norm"] = float(torch.stack([p.grad.double().square().sum() for p in params]).sum().sqrt()) / n
        record["activation_gradient_norm"] = np.sqrt(record.pop("activation_gradient_squared")) / n
        for key, numerator, denominator in (
            ("mean_neighbor_cosine", "cosine_sum", "molecules_with_valid_bonds"),
            ("mean_pairwise_distance", "distance_sum", "molecules_with_pairs"),
            ("mean_hidden_variance", "variance_sum", "molecules"),
        ):
            total = record.pop(numerator)
            record[key] = total / record[denominator] if record[denominator] else np.nan
    model.zero_grad(set_to_none=True)
    return accumulated


def depth_report(cv, inputs, run_dir, output, restore_model):
    primary = cv.loc[cv.architecture.isin(["gcn", "gine", "gatv2", "mpnn"]) & cv.variant.eq("full")]
    if (len(primary) != 24 or primary.duplicated(["architecture", "depth", "fold"]).any()
            or set(primary.depth) != {3, 5}):
        raise ValueError("Для сравнения глубин нужны 24 независимые записи CV четырёх архитектур")
    depth = primary.groupby(["architecture", "depth"], as_index=False).agg(
        mean_cv_mae=("mae", "mean"), std_cv_mae=("mae", "std"), folds=("fold", "size"),
        mean_best_epoch=("best_epoch", "mean"), mean_cv_rmse=("rmse", "mean"),
    )
    if not depth.folds.eq(3).all():
        raise ValueError("Каждая глубина должна быть оценена на трёх фолдах")
    depth.to_csv(output / "depth_analysis.csv", index=False)
    _, targets, ids = inputs.source.training_arrays("descriptors")
    records = []
    for item in primary.itertuples():
        fold = int(item.fold)
        if fold not in range(len(inputs.source.folds)):
            raise ValueError("Неизвестный фолд графовой модели")
        _, held_out = inputs.source.folds[fold]
        path = run_dir / item.architecture / f"depth_{item.depth}" / "cv" / f"fold_{fold}"
        net = restore_model(path)
        dataset = MolecularGraphDataset(inputs.store, ids[held_out], targets[held_out])
        loader = create_dataloader(dataset, batch_size=128, shuffle=False, seed=42)
        for layer, metrics in enumerate(diagnose_layers(net, loader), start=1):
            records.append(dict(architecture=item.architecture, depth=item.depth, fold=fold, layer=layer,
                                **metrics))
    geometry = pd.DataFrame(records)
    geometry.to_csv(output / "oversmoothing_analysis.csv", index=False)
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    for name, group in depth.groupby("architecture"):
        ax.errorbar(group.depth, group.mean_cv_mae, yerr=group.std_cv_mae, marker="o", capsize=3, label=name)
    ax.set(xlabel="Глубина, слои", ylabel="Средняя CV MAE ± SD, LogS", xticks=[3, 5])
    ax.legend()
    fig.savefig(output / "figures/depth_vs_mae.png", dpi=150)
    fig = Figure(figsize=(10.5, 6), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True).ravel()
    for ax, (family, rows) in zip(axes, geometry.groupby("architecture", sort=True), strict=True):
        for d, group in rows.groupby("depth"):
            mean = group.groupby("layer").mean(numeric_only=True)
            ax.plot(mean.index, mean.mean_neighbor_cosine, marker="o", label=f"{d} слоя" if d == 3 else f"{d} слоёв")
        ax.set(title=family, xlabel="Слой", ylabel="Сходство соседей", xticks=range(1, 6))
        ax.legend()
    fig.savefig(output / "figures/embedding_similarity.png", dpi=150)
    return depth, geometry


def ablation_report(cv):
    edge = cv.loc[cv.variant.eq("full") & cv.architecture.isin(["gine", "mpnn", "gatv2"])]
    scores = edge.groupby(["architecture", "depth"]).mae.mean().sort_index()
    architecture, depth = scores.idxmin()
    variations = cv.loc[cv.variant.isin(["no_edges", "no_stereo", "mean_only", "sum_only", "no_residual"])].copy()
    if not variations.architecture.eq(architecture).all() or not variations.depth.eq(depth).all():
        raise ValueError("Абляции должны использовать одну выбранную edge-aware модель и глубину")
    hybrid = cv.loc[cv.variant.eq("graph_descriptors")]
    if hybrid.empty:
        hybrid = cv.loc[cv.variant.eq("full") & cv.architecture.eq("hybrid")]
    if not hybrid.depth.eq(depth).all():
        raise ValueError("Глубина гибридного контроля отличается от базовой модели")
    control = edge.loc[edge.architecture.eq(architecture) & edge.depth.eq(depth)]
    all_runs = pd.concat([control, variations, hybrid.assign(variant="graph_descriptors")])
    variants = {"full", "no_edges", "no_stereo", "mean_only", "sum_only", "no_residual", "graph_descriptors"}
    if (set(all_runs.variant) != variants or all_runs.duplicated(["variant", "fold"]).any()
            or not all_runs.groupby("variant").fold.apply(lambda x: set(x) == {0, 1, 2}).all()):
        raise ValueError("Для семи абляций требуются три одинаковых фолда")
    all_runs = all_runs.merge(control[["fold", "mae"]].rename(columns={"mae": "reference_mae"}),
                              on="fold", validate="many_to_one")
    all_runs["delta_mae"] = all_runs.mae - all_runs.reference_mae
    return all_runs.sort_values(["variant", "fold"]).reset_index(drop=True)
