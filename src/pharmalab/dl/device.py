import platform

import torch


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name not in ("auto", "mps"):
        raise ValueError(f"Неизвестное устройство: {device_name!r}")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if device_name == "mps":
        raise RuntimeError("Запрошено Apple MPS, но PyTorch не может использовать это устройство")
    return torch.device("cpu")


def synchronize_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type != "cpu":
        raise ValueError(f"Неподдерживаемое устройство: {device}")


def get_device_info(device: torch.device) -> dict:
    return {
        "device": str(device), "architecture": platform.machine(), "system": platform.system(),
        "torch_version": str(torch.__version__), "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(), "cpu_threads": torch.get_num_threads(),
    }
