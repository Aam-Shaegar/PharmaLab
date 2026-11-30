import json
import random

import numpy as np
import pytest
import torch

from pharmalab.dl import trainer
from pharmalab.dl.checkpoints import capture_rng, load_checkpoint, restore_rng, save_checkpoint
from pharmalab.dl.dataset import MolecularDataset, create_dataloader
from pharmalab.dl.models.mlp import MolecularMLP
from pharmalab.dl.reproducibility import set_global_seed
from pharmalab.schema import PROJECT_ROOT


def test_safe_state_and_identity(tmp_path):
    path = tmp_path / "last_checkpoint.pt"
    save_checkpoint({"signature": {"v": 1}, "epoch": 1, "weights": torch.ones(3)}, path)
    assert torch.equal(load_checkpoint(path, {"v": 1})["weights"], torch.ones(3))
    with pytest.raises(ValueError, match="изменились"):
        load_checkpoint(path, {"v": 2})


def test_rng_roundtrip_for_shuffle_dropout_python_and_numpy():
    device = torch.device("cpu")
    dataset = MolecularDataset(np.ones((9, 17)), np.arange(9), np.arange(9))
    loader = create_dataloader(dataset, 3, True, 42)
    saved = capture_rng(device, [loader])
    def draw():
        return random.random(), np.random.rand(), torch.rand(2), next(iter(loader))["row_id"]
    a = draw()
    restore_rng(saved, device, [loader])
    b = draw()
    assert a[:2] == b[:2]
    assert all(torch.equal(x, y) for x, y in zip(a[2:], b[2:], strict=True))


def test_epoch_resume_matches_uninterrupted_dropout_adamw_and_lr(tmp_path, monkeypatch):
    cfg = json.loads((PROJECT_ROOT / "configs/mlp.json").read_bytes())
    cfg["loss_function"] = "huber"
    device = torch.device("cpu")
    rng = np.random.default_rng(71)
    n = 31
    ds = MolecularDataset(rng.normal(size=(n, 17)), rng.normal(size=n), np.arange(n))

    def run(out, resume):
        set_global_seed(42)
        model = MolecularMLP(17, [12, 4], dropout=.25)
        fit = create_dataloader(ds, 8, True, 42)
        val = create_dataloader(ds, 13, False, 42)
        result = trainer.fit_model(model, fit, val, cfg, device, epochs=4, checkpoint_dir=out,
                                   signature={"data_sha": "unit"}, resume=resume)
        return model.state_dict(), result

    first, first_result = run(tmp_path / "full", False)
    original = trainer.save_checkpoint
    def interrupt(state, path):
        original(state, path)
        if state.get("epoch") == 2 and path.name == "last_checkpoint.pt":
            raise InterruptedError("Тестовая граница эпох")
    monkeypatch.setattr(trainer, "save_checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        run(tmp_path / "resumed", False)
    monkeypatch.setattr(trainer, "save_checkpoint", original)
    resumed, result = run(tmp_path / "resumed", True)
    assert all(torch.equal(first[key], resumed[key]) for key in first)
    assert result["best_epoch"] == first_result["best_epoch"]
    for i, (a, b) in enumerate(zip(first_result["history"], result["history"], strict=True)):
        assert {k: a[k] for k in a if k != "epoch_time_seconds"} == {k: b[k] for k in b if k != "epoch_time_seconds"}
        expected = 1e-5 + (.001 - 1e-5) * (1 + np.cos(np.pi * i / 150)) / 2
        assert a["learning_rate"] == pytest.approx(expected)
    assert (tmp_path / "resumed/best_checkpoint.pt").is_file()
