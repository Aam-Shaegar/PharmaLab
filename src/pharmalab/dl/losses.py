import math

from torch import nn


def get_loss_function(name: str, huber_delta: float = 1.0) -> nn.Module:
    if name == "mse":
        return nn.MSELoss(reduction="mean")
    if name == "mae":
        return nn.L1Loss(reduction="mean")
    if name == "huber":
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError("Порог Huber должен быть конечным положительным числом")
        return nn.HuberLoss(delta=huber_delta, reduction="mean")
    raise ValueError(f"Неизвестная функция потерь: {name}")
