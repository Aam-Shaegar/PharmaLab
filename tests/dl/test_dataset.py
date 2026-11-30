import numpy as np
import pytest
import torch

from pharmalab.dl.dataset import MolecularDataset, create_dataloader


def sample():
    return MolecularDataset(np.ones((11, 17), dtype=np.float64), np.linspace(0, 1, 11), np.arange(100, 111))


def test_single_item_and_float64_reference_targets():
    data = sample()
    row = data[1]
    assert len(data) == 11
    assert row["features"].shape == (17,) and row["features"].dtype == torch.float32
    assert row["target"].shape == (1,) and row["target"].dtype == torch.float32
    assert row["row_id"].shape == () and row["row_id"].dtype == torch.int64
    assert row["row_id"].item() == 101
    assert row["features"].device.type == "cpu"
    assert data.original_targets[1] == 0.1 and data.original_targets.dtype == np.float64


@pytest.mark.parametrize("y", [np.zeros(11), np.zeros((11, 1))])
def test_batch_shapes_and_incomplete_batch(y):
    ds = MolecularDataset(np.ones((11, 2), dtype=np.uint8), y, np.arange(11))
    loader = create_dataloader(ds, batch_size=4, shuffle=False, seed=42)
    result = list(loader)
    assert [x["features"].shape for x in result] == [(4, 2), (4, 2), (3, 2)]
    assert [x["target"].shape for x in result] == [(4, 1), (4, 1), (3, 1)]
    assert torch.equal(torch.cat([x["row_id"] for x in result]), ds.row_ids)
    assert loader.num_workers == 0 and not loader.pin_memory


@pytest.mark.parametrize("x,y,ids", [
    ([1, 2], [0, 1], [0, 1]), ([[1]], [1, 2], [0]), ([[0], [1]], [2, 3], [1, 1]),
    ([[np.nan]], [1], [1]), ([[0]], [np.inf], [1]), ([[1e100]], [1], [1]),
    ([[1]], [1], [0.5]), ([[1]], [1], [-1]), (np.empty((0, 17)), [], []),
])
def test_rejects_invalid_dataset(x, y, ids):
    with pytest.raises(ValueError):
        MolecularDataset(x, y, ids)


def test_shuffled_loader_can_replay_next_epoch_from_its_generator():
    first = create_dataloader(sample(), 4, True, 42)
    order_a = torch.cat([row["row_id"] for row in first])
    state = first.generator.get_state()
    order_b = torch.cat([row["row_id"] for row in first])
    rebuilt = create_dataloader(sample(), 4, True, 42)
    assert torch.equal(order_a, torch.cat([row["row_id"] for row in rebuilt]))
    assert not torch.equal(order_a, order_b)
    rebuilt.generator.set_state(state)
    assert torch.equal(order_b, torch.cat([row["row_id"] for row in rebuilt]))
