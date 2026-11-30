import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


class CheckpointMismatch(ValueError):
    pass


@contextmanager
def atomic_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        draft = Path(file.name)
    try:
        yield draft
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def save_checkpoint(state: dict, path: Path) -> None:
    with atomic_path(Path(path)) as draft:
        torch.save(state, draft)


def load_checkpoint(path: Path, signature: dict) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["signature"] != signature:
        raise CheckpointMismatch("Контрольные суммы, устройство или параметры checkpoint изменились")
    return state


def capture_rng(device, loaders) -> dict:
    algorithm, keys, index, has_gaussian, cached = np.random.get_state()
    state = {
        "python": random.getstate(), "numpy": [algorithm, keys.tolist(), index, has_gaussian, cached],
        "torch": torch.get_rng_state(),
        "loaders": [loader.generator.get_state() for loader in loaders],
    }
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state: dict, device, loaders) -> None:
    algorithm, keys, index, has_gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), index, has_gaussian, cached))
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"])
    for loader, rng in zip(loaders, state["loaders"], strict=True):
        loader.generator.set_state(rng)
