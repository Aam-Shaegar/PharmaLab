from math import inf, isfinite

from torch import nn


class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 0.001):
        if type(patience) is not int or patience < 1 or not isfinite(min_delta) or min_delta < 0:
            raise ValueError("Ожидаются положительный patience и неотрицательный min_delta")
        self.patience = patience
        self.min_delta = min_delta
        self.best_metric = inf
        self.best_epoch = 0
        self.best_state_dict = None
        self.patience_reference = inf
        self.counter = 0
        self.should_stop = False

    def step(self, metric: float, epoch: int, model: nn.Module) -> bool:
        if not isfinite(metric) or epoch < 1:
            raise ValueError("Нужны конечная MAE и положительный номер эпохи")
        if metric < self.best_metric:
            self.best_metric = float(metric)
            self.best_epoch = int(epoch)
            self.best_state_dict = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        if metric < self.patience_reference and self.patience_reference - metric >= self.min_delta:
            self.patience_reference = float(metric)
            self.counter = 0
        else:
            self.counter += 1
        self.should_stop = self.counter >= self.patience
        return self.should_stop

    def restore_best_weights(self, model: nn.Module) -> None:
        if self.best_state_dict is None:
            raise ValueError("Для восстановления нужны веса хотя бы одной контрольной эпохи")
        model.load_state_dict(self.best_state_dict, strict=True)

    def state_dict(self) -> dict:
        return {name: getattr(self, name) for name in ("best_metric", "best_epoch", "best_state_dict",
                                                       "patience_reference", "counter", "should_stop")}

    def load_state_dict(self, state: dict) -> None:
        for name in self.state_dict():
            setattr(self, name, state[name])
