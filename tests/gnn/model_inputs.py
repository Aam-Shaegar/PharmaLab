import torch
from torch_geometric.data import Batch

from pharmalab.gnn.graph_builder import smiles_to_graph


ARCHITECTURES = ("gcn", "gine", "gatv2", "mpnn", "atom_pooling", "hybrid")
MOLECULES = ("CCO", "CC(O)C", "Oc1ccccc1", "[Na+].[Cl-]", "C")


def graph_batch(smiles=MOLECULES) -> Batch:
    graphs = []
    for value in smiles:
        graph = smiles_to_graph(value)
        graph.descriptors = torch.arange(17, dtype=torch.float32).reshape(1, -1) / 17
        graphs.append(graph)
    return Batch.from_data_list(graphs)
