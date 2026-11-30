import pytest
import torch
from torch import nn

from pharmalab.dl.early_stopping import EarlyStopping


def test_small_improvements_accumulate_against_reference():
    model = nn.Linear(1, 1)
    stop = EarlyStopping(patience=3, min_delta=.1)
    for epoch, score in enumerate([1., .96, .89, .88, .87], start=1):
        with torch.no_grad():
            model.weight.fill_(epoch)
        assert not stop.step(score, epoch, model)
    with torch.no_grad():
        model.weight.fill_(6)
    assert stop.step(.875, 6, model)
    assert stop.best_epoch == 5 and stop.patience_reference == .89
    stop.restore_best_weights(model)
    assert model.weight.item() == 5


def test_ties_do_not_reset_patience():
    s = EarlyStopping(patience=2, min_delta=0)
    model = nn.Linear(1, 1)
    assert [s.step(1., e, model) for e in (1, 2, 3)] == [False, False, True]
    assert s.best_epoch == 1


def test_monotone_improvement_reaches_budget():
    s = EarlyStopping(patience=2)
    model = nn.Linear(1, 1)
    assert not any(s.step(1 / epoch, epoch, model) for epoch in range(1, 6))
    assert s.best_epoch == 5


def test_empty_and_nonfinite_monitor_rejected():
    s = EarlyStopping()
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError):
        s.restore_best_weights(model)
    with pytest.raises(ValueError):
        s.step(float("nan"), 1, model)
