import json

import numpy as np
import pandas as pd
import pytest
import torch

from pharmalab.dl.reproducibility import set_global_seed
from pharmalab.gnn.dataset import MolecularGraphDataset, create_dataloader
from pharmalab.gnn.experiment import ARCHITECTURES
from pharmalab.gnn.graph_builder import smiles_to_graph
from pharmalab.gnn.graph_store import GraphStore
from pharmalab.gnn.models import build_model
from pharmalab.gnn.smoke import overfit_graphs
from pharmalab.gnn.trainer import fit_model, train_one_epoch, validate_one_epoch
from pharmalab.schema import PROJECT_ROOT


def sample_loader(shuffle=False):
    ids = np.array([4, 19, 51, 60, 73])
    store = GraphStore.from_graphs(ids, [smiles_to_graph(s) for s in ["C", "CCC", "CO", "CCO", "N"]])
    y = np.array([1., 1.5, 1.2, 1.7, 0.6])
    return create_dataloader(MolecularGraphDataset(store, ids, y), 2, shuffle, 42), pd.Series(y, index=ids)


def test_graph_mean_loss_weights_last_batch_and_counts_nodes():
    set_global_seed(42)
    loader, actual = sample_loader()
    model = build_model("gine", depth=1, hidden_dim=8, dropout=0.)
    loss = torch.nn.MSELoss()
    device = torch.device("cpu")
    expected = validate_one_epoch(model, loader, loss, device, target_by_id=actual)
    result = train_one_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0), loss, device)
    assert result["samples_processed"] == 5
    assert result["optimizer_steps"] == 3
    assert result["throughput"]["nodes_processed"] == 10
    assert result["throughput"]["directed_edges_processed"] == 10
    assert result["loss"] == pytest.approx(expected["loss"])
    assert np.array_equal(expected["row_ids"], actual.index)
    assert result["throughput"]["process_peak_rss_bytes"] > 0


def test_resume_at_epoch_boundary_restores_rng_and_predictions(tmp_path):
    cfg = json.loads((PROJECT_ROOT / "configs/gnn.json").read_bytes())
    cfg["training"]["max_epochs"] = 3

    def train(path=None, resume=False, callback=None):
        set_global_seed(42)
        model = build_model("gcn", depth=1, hidden_dim=8, dropout=.2)
        loader, _ = sample_loader(shuffle=True)
        validation, actual = sample_loader()
        record = fit_model(model, loader, validation, cfg, torch.device("cpu"), target_by_id=actual,
                           checkpoint_dir=path, resume=resume, signature={"synthetic": True}, epoch_callback=callback)
        return model.state_dict(), record

    def interrupt(row):
        if row["epoch"] == 2:
            raise InterruptedError

    reference, fitted = train()
    with pytest.raises(InterruptedError):
        train(tmp_path, callback=interrupt)
    recovered, record = train(tmp_path, resume=True)
    assert record["best_epoch"] == fitted["best_epoch"]
    assert [r["validation_mae"] for r in record["history"]] == [r["validation_mae"] for r in fitted["history"]]
    for key in reference:
        torch.testing.assert_close(reference[key], recovered[key], rtol=0, atol=0)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_overfit_graph_batch(architecture):
    result = overfit_graphs(architecture)
    assert result["changed_parameters"] and result["graphs"] == 16
    assert result["updates"] <= 1000 and result["mae"] <= .05
