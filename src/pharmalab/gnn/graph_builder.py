import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler
from torch_geometric.data import Data

from ..molecules import parse_smiles
from ..standardization import standardize_smiles
from .atom_features import NODE_FEATURE_DIM, encode_atom
from .bond_features import EDGE_FEATURE_DIM, encode_bond


def graph_molecule(smiles: str) -> Chem.Mol:
    molecule = parse_smiles(standardize_smiles(smiles))
    rdCIPLabeler.AssignCIPLabels(molecule)
    return molecule


def molecule_to_data(molecule: Chem.Mol) -> Data:
    nodes = np.stack([encode_atom(atom) for atom in molecule.GetAtoms()])
    directed = 2 * molecule.GetNumBonds()
    edges = np.empty((2, directed), dtype=np.int64)
    attributes = np.empty((directed, EDGE_FEATURE_DIM), dtype=np.float32)
    for i, bond in enumerate(molecule.GetBonds()):
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges[:, 2 * i] = begin, end
        edges[:, 2 * i + 1] = end, begin
        attributes[2 * i:2 * i + 2] = encode_bond(bond)
    graph = Data(x=torch.from_numpy(nodes), edge_index=torch.from_numpy(edges),
                 edge_attr=torch.from_numpy(attributes), num_nodes=len(nodes))
    validate_graph(graph)
    return graph


def smiles_to_graph(smiles: str) -> Data:
    return molecule_to_data(graph_molecule(smiles))


def validate_graph(graph: Data) -> None:
    x, edges, attributes = graph.x, graph.edge_index, graph.edge_attr
    if x is None or x.ndim != 2 or x.shape[1] != NODE_FEATURE_DIM or len(x) == 0 or x.dtype != torch.float32:
        raise ValueError("Граф должен содержать непустую матрицу атомных признаков float32 ширины 52")
    if graph.num_nodes != len(x) or not torch.isfinite(x).all():
        raise ValueError("Размер или значения матрицы атомных признаков некорректны")
    if edges is None or edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.int64:
        raise ValueError("Индексы рёбер должны образовывать матрицу int64 размера (2, E)")
    if attributes is None or attributes.shape != (edges.shape[1], EDGE_FEATURE_DIM) or attributes.dtype != torch.float32:
        raise ValueError("Требуется по 14 признаков float32 на направленное ребро")
    if not torch.isfinite(attributes).all():
        raise ValueError("Признаки связей должны быть конечными")
    if edges.numel() == 0:
        return
    source, target = edges
    if edges.min() < 0 or edges.max() >= len(x) or (source == target).any():
        raise ValueError("Неверные индексы ребра или обнаружена петля")
    forward = source * len(x) + target
    reverse = target * len(x) + source
    order = forward.argsort()
    inverse = reverse.argsort()
    keys = forward[order]
    if ((keys[1:] == keys[:-1]).any() or not torch.equal(keys, reverse[inverse])
            or not torch.equal(attributes[order], attributes[inverse])):
        raise ValueError("Каждой химической связи нужна единственная пара согласованных направленных рёбер")
