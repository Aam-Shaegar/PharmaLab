import torch
from torch_geometric.data import Batch

from ..dl.reproducibility import set_global_seed
from .experiment import ARCHITECTURES
from .graph_builder import smiles_to_graph
from .models import build_model


def synthetic_batch():
    graphs = []
    for carbons in range(1, 5):
        for oxygens in range(4):
            graph = smiles_to_graph("C" * carbons + "O" * oxygens)
            graph.y = torch.tensor([[0.5 * carbons - 0.8 * oxygens + 1]], dtype=torch.float32)
            graphs.append(graph)
    return Batch.from_data_list(graphs)


def probe_operators(device, seed):
    results = {}
    for arch in (*ARCHITECTURES, "atom_pooling", "hybrid"):
        backbones = ARCHITECTURES if arch == "hybrid" else ("gine",)
        for backbone in backbones:
            set_global_seed(seed)
            batch = synthetic_batch().to(device)
            batch.descriptors = torch.zeros((batch.num_graphs, 17), device=device)
            model = build_model(arch, backbone=backbone).to(device)
            optimizer = torch.optim.AdamW(model.parameters())
            before = [p.detach().clone() for p in model.parameters()]
            prediction = model(batch)
            if prediction.shape != batch.y.shape or not torch.isfinite(prediction).all():
                raise RuntimeError(f"Некорректный прямой проход {arch} на {device}")
            torch.nn.functional.mse_loss(prediction, batch.y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            if all(torch.equal(p, q) for p, q in zip(before, model.parameters(), strict=True)):
                raise RuntimeError(f"Шаг оптимизации не изменил веса {arch}")
            results[arch if arch != "hybrid" else f"hybrid_{backbone}"] = True
    return results


def overfit_graphs(architecture, seed=42):
    set_global_seed(seed)
    batch = synthetic_batch()
    model = build_model(architecture, dropout=0.).eval()
    initial = [param.detach().clone() for param in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0)
    for step in range(1, 1001):
        optimizer.zero_grad(set_to_none=True)
        predictions = model(batch)
        if predictions.shape != (16, 1) or not torch.isfinite(predictions).all():
            raise FloatingPointError("Некорректный прогноз синтетического графа")
        torch.nn.functional.mse_loss(predictions, batch.y).backward()
        optimizer.step()
        with torch.no_grad():
            mae = float((model(batch) - batch.y).abs().mean())
        if mae <= .05:
            if all(torch.equal(param, before) for param, before in zip(model.parameters(), initial, strict=True)):
                raise RuntimeError("Веса графовой модели не изменились")
            return {"architecture": architecture, "graphs": batch.num_graphs, "updates": step, "mae": mae,
                    "changed_parameters": True, "device": "cpu"}
    raise AssertionError(f"{architecture}: MAE {mae:.5f} после 1000 обновлений")
