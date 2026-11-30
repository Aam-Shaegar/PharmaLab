import pytest
import torch

from pharmalab.dl.device import get_device_info, resolve_device, synchronize_device


def test_cpu_device():
    device = resolve_device("cpu")
    assert device.type == "cpu"
    assert get_device_info(device)["torch_version"] == torch.__version__
    assert get_device_info(device)["device"] == "cpu"
    assert synchronize_device(device) is None


@pytest.mark.parametrize("available,selected", [(True, "mps"), (False, "cpu")])
def test_auto_device_follows_mps_availability(monkeypatch, available, selected):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
    assert resolve_device("auto").type == selected


def test_explicit_unavailable_mps_raises(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS"):
        resolve_device("mps")


def test_unknown_device_rejected():
    with pytest.raises(ValueError):
        resolve_device("gpu")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS недоступен")
def test_mps_executes_and_synchronizes():
    device = resolve_device("mps")
    value = torch.tensor([2.], device=device) ** 2
    synchronize_device(device)
    assert value.cpu().item() == 4
