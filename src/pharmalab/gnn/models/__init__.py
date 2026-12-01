from .atom_pooling import AtomPoolingRegressor
from .base import GraphRegressor
from .gatv2 import MolecularGATv2
from .gcn import MolecularGCN
from .gine import MolecularGINE
from .hybrid import HybridMolecularGNN
from .mpnn import MolecularMPNN


def build_model(
    architecture: str, depth: int = 3, *, hidden_dim: int = 128, dropout: float = 0.2,
    pooling: str = "mean_sum", residual: bool = True, ablation: str = "none", backbone: str = "gine",
) -> GraphRegressor:
    graph_architecture = backbone if architecture == "hybrid" else architecture
    settings = dict(hidden_dim=hidden_dim, dropout=dropout, pooling=pooling, residual=residual, ablation=ablation)
    if graph_architecture == "mpnn":
        model = MolecularMPNN(num_steps=depth, **settings)
    else:
        types = {"gcn": MolecularGCN, "gine": MolecularGINE, "gatv2": MolecularGATv2, "atom_pooling": AtomPoolingRegressor}
        if graph_architecture not in types:
            raise ValueError(f"Неизвестная архитектура: {graph_architecture}")
        model = types[graph_architecture](num_layers=depth, **settings)
    if architecture == "hybrid":
        if backbone == "atom_pooling":
            raise ValueError("Гибридная модель требует энкодер с передачей сообщений")
        return HybridMolecularGNN(model, dropout=dropout)
    return model


__all__ = [
    "AtomPoolingRegressor", "GraphRegressor", "HybridMolecularGNN", "MolecularGATv2",
    "MolecularGCN", "MolecularGINE", "MolecularMPNN", "build_model",
]
