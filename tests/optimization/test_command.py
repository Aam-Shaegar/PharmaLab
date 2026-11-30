import json
from types import SimpleNamespace

import pytest

from src.optimize_models import DEFAULT_CONFIG, bind_protocol, configuration


def test_protocol_accepts_resume_on_same_data(tmp_path):
    config = configuration(DEFAULT_CONFIG)
    source = SimpleNamespace(provenance={"dataset_sha256": "a", "cv_folds_sha256": "b"})
    bind_protocol(config, source, tmp_path)
    old = (tmp_path / "protocol.json").read_bytes()
    bind_protocol(config, source, tmp_path)
    assert old == (tmp_path / "protocol.json").read_bytes()


def test_resume_rejects_changed_folds(tmp_path):
    config = configuration(DEFAULT_CONFIG)
    bind_protocol(config, SimpleNamespace(provenance={"cv_folds_sha256": "old"}), tmp_path)
    with pytest.raises(ValueError, match="каталог|output-dir"):
        bind_protocol(config, SimpleNamespace(provenance={"cv_folds_sha256": "new"}), tmp_path)


def test_budget_change_requires_new_version(tmp_path):
    settings = json.loads(DEFAULT_CONFIG.read_bytes())
    settings["search"]["trials_per_candidate"] = 10
    file = tmp_path / "config.json"
    file.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="версии"):
        configuration(file)
    settings["experiment_version"] = "1.1"
    file.write_text(json.dumps(settings))
    assert configuration(file)["search"]["trials_per_candidate"] == 10


def test_seed_override_applies_to_randomized_blocks():
    settings = configuration(DEFAULT_CONFIG, 12)
    assert [settings[k]["seed"] for k in ("search", "bootstrap", "learning_curves")] == [12, 12, 12]
    assert settings["allow_test_evaluation"] is False


def test_independent_modes_can_initialize_same_protocol(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    source = SimpleNamespace(provenance={"dataset_sha256": "a", "cv_folds_sha256": "b"})
    config = configuration(DEFAULT_CONFIG)
    with ThreadPoolExecutor(max_workers=4) as workers:
        futures = [workers.submit(bind_protocol, config, source, tmp_path) for _ in range(12)]
        for f in futures:
            f.result()
    assert json.loads((tmp_path / "protocol.json").read_bytes())["dataset_sha256"] == "a"
