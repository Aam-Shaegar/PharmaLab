import numpy as np
import pytest
import torch

from gnn.dataset import MolecularGraphDataset, create_dataloader
from gnn.graph_builder import smiles_to_graph
from gnn.graph_store import GraphStore


@pytest.fixture
def store():
    return GraphStore.from_graphs(np.array([90, 11, 42]), [smiles_to_graph(s) for s in ("CO", "[Na+].[Cl-]", "CCO")])


def test_dataset_aligns_supplied_row_ids(store):
    descriptors = np.arange(34).reshape(2, 17)
    dataset = MolecularGraphDataset(store, np.array([42, 90]), np.array([-0.5, 1.5]), descriptors)
    first = dataset[0]
    assert first.row_id.tolist() == [42] and first.y.tolist() == [[-0.5]] and first.num_nodes == 3
    assert first.y.dtype == first.descriptors.dtype == torch.float32 and first.row_id.dtype == torch.long
    np.testing.assert_array_equal(dataset[1].descriptors.numpy(), descriptors[1:])


def test_batch_offsets_isolated_vertices_and_edges(store):
    dataset = MolecularGraphDataset(store, np.array([90, 11, 42]), np.array([-1, -2, -3]))
    batch, = create_dataloader(dataset, 3, False, 42)
    assert batch.ptr.tolist() == [0, 2, 4, 7] and batch.num_graphs == 3
    assert batch.row_id.tolist() == [90, 11, 42] and batch.y.shape == (3, 1)
    assert torch.equal(batch.batch[batch.edge_index[0]], batch.batch[batch.edge_index[1]])
    assert torch.equal(batch.edge_index[:, 2:], store.graph(42).edge_index + 4)
    assert "descriptors" not in batch


def test_shuffling_is_seeded_and_last_batch_is_retained(store):
    ids = np.array([90, 11, 42])
    dataset = MolecularGraphDataset(store, ids, np.ones(3))
    first = [batch.row_id.tolist() for batch in create_dataloader(dataset, 2, True, 44)]
    assert first == [batch.row_id.tolist() for batch in create_dataloader(dataset, 2, True, 44)]
    assert list(map(len, first)) == [2, 1] and sorted(first[0] + first[1]) == sorted(ids)


@pytest.mark.parametrize(("ids", "targets", "descriptors"), [([4], [0], None), ([90, 90], [0, 0], None),
    ([90], [np.nan], None), ([90], [0, 1], None), ([90], [0], [[0] * 16]), ([90], [0], [[np.inf] * 17])])
def test_dataset_validates_input(store, ids, targets, descriptors):
    with pytest.raises(ValueError):
        MolecularGraphDataset(store, np.array(ids), np.array(targets), descriptors)
