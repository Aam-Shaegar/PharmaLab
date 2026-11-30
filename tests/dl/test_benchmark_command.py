import json

import numpy as np
import pandas as pd
import pytest

from src import benchmark_mlp as cli
from pharmalab.dl.device_benchmark import choose_device, measured_device
from pharmalab.dl.source import ExperimentSource


def timings(mps_times):
    return pd.DataFrame({"device": ["cpu"] * 3 + ["mps"] * 3, "repeat": [1, 2, 3] * 2,
                         "status": "success", "median_epoch_seconds": [1., 1., 1., *mps_times],
                         "train_loss": .75, "validation_mae": .9})


def test_device_requires_consistent_speed_and_quality():
    fast = timings([.6, .7, .8])
    assert choose_device(fast) == "mps"
    fast.loc[fast.device == "mps", "validation_mae"] = 1.5
    assert choose_device(fast) == "cpu"
    assert choose_device(timings([.7, .8, .9])) == "cpu"


def test_device_measurements_are_bound_to_data_and_seed(tmp_path):
    path = tmp_path / "device.csv"
    timings([1, 1, 1]).assign(seed=42, signature="a", selected_device="cpu").to_csv(path, index=False)
    assert measured_device(path, {"signature": "a"}, 42) == "cpu"
    with pytest.raises(ValueError):
        measured_device(path, {"signature": "b"}, 42)
    with pytest.raises(ValueError):
        measured_device(path, {"signature": "a"}, 7)


def test_configuration_keeps_test_locked(tmp_path):
    policy = json.loads(cli.CONFIG.read_bytes())
    policy["allow_test_evaluation"] = True
    path = tmp_path / "config.json"
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError):
        cli.read_policy(path)


def test_source_rejects_test_before_loading_it():
    source = ExperimentSource.__new__(ExperimentSource)
    source.rows = {"train": (), "validation": ()}
    with pytest.raises(ValueError):
        source._load("test", "morgan")


def test_full_completes_selection_before_validation(monkeypatch, tmp_path):
    events = []
    class Source:
        def train(self, feat):
            return type("Train", (), {"X": np.empty((2, 17))})()

        def validation(self, feat):
            events.append(("validation", feat))
            return feat

    def cv(cfg):
        events.append(("cv", cfg["feature_set"], cfg["loss_function"]))
        return {key: cfg[key] for key in ("architecture", "feature_set", "loss_function")} | {
            "cv_mae_mean": 1., "cv_rmse_mean": 2., "refit_epochs": 12, "fit_time_seconds": 1.2}

    def final(cfg, best, validation):
        assert best["loss_function"] == "mse"
        assert validation() == cfg["feature_set"]
        return {"validation_mae": .8}

    monkeypatch.setattr(cli, "run_cross_validation", cv)
    monkeypatch.setattr(cli, "run_final", final)
    args = cli.parse_args(["--mode", "full", "--architecture", "small"])
    cli.train_matrix(args, Source(), {"device": "cpu"}, tmp_path, {})
    assert [e[0] for e in events] == ["cv"] * 6 + ["validation"] * 3
