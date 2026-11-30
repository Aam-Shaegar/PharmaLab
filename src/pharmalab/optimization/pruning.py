from functools import partial
from pathlib import Path

import optuna
import pandas as pd

from ..dl.preprocessing import fit_preprocessor, transform_features
from ..dl.source import ExperimentSource
from ..ml.artifacts import write_json
from .objectives import fit_mlp
from .search_spaces import suggest_parameters
from .tuner import _digest, create_study, run_optimization


def _diagnostic(trial, name, train, validation, seed):
    params = suggest_parameters(trial, name)
    best = float("inf")

    def report(epoch):
        nonlocal best
        value = epoch["validation_mae"]
        best = min(best, value)
        trial.report(value, epoch["epoch"])
        if trial.should_prune():
            trial.set_user_attr("epochs", epoch["epoch"])
            trial.set_user_attr("best_mae", best)
            raise optuna.TrialPruned()

    _, result = fit_mlp(name, params, *train, validation=validation, seed=seed, epochs=50, epoch_callback=report)
    trial.set_user_attr("epochs", len(result["history"]))
    trial.set_user_attr("best_mae", best)
    return best


def run_pruning(row, config, artifacts, reports, resume):
    name, features = row["model_name"], row["feature_set"]
    path = Path(artifacts) / "pruning.db"
    directory = Path(reports) / "pruning"
    directory.mkdir(parents=True, exist_ok=True)
    seed = config["search"]["seed"]
    source = ExperimentSource()
    X, y, ids = source.training_arrays(features)
    train, hold = source.folds[0]
    scaler = fit_preprocessor(X[train], features)
    training = (transform_features(X[train], scaler), y[train], ids[train])
    validation = (transform_features(X[hold], scaler), y[hold], ids[hold])
    target = partial(_diagnostic, name=name, train=training, validation=validation, seed=seed)
    signature = {**source.provenance, "model": name, "features": features, "seed": seed, "fold": 0,
                 "max_epochs": 50, "trials": 10, "config_sha256": _digest(config)}
    records, previous = [], None
    for kind, pruner in (("nop", optuna.pruners.NopPruner()),
                         ("median", optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=10))):
        study = create_study(f"{name}_{kind}", str(path), seed, startup_trials=5, pruner=pruner)
        if study.trials and (not resume or study.user_attrs.get("signature") != signature):
            raise ValueError("Для продолжения теста pruning нужны прежние параметры и --resume")
        study.set_user_attr("signature", signature)
        if previous is not None:
            for original in previous.trials[len(study.trials):]:
                study.enqueue_trial(original.params)
        run_optimization(study, target, 10)
        if any(t.state not in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials):
            raise RuntimeError("Не все сравнения pruning завершились корректно")
        for t in study.trials:
            if previous is not None and t.params != previous.trials[t.number].params:
                raise RuntimeError("Сравнение pruning требует одинаковых гиперпараметров")
            records.append({"pruner": kind, "trial": t.number, "state": t.state.name, "epochs": t.user_attrs["epochs"],
                            "best_observed_mae": t.user_attrs["best_mae"]})
        if kind == "nop":
            previous = study
    frame = pd.DataFrame(records)
    frame.to_csv(directory / "trials.csv", index=False)
    stats = {}
    for kind, block in frame.groupby("pruner"):
        completed = block[block.state.eq("COMPLETE")]
        stats[kind] = {"epochs": int(block.epochs.sum()), "completed": len(completed),
                       "pruned": int(block.state.eq("PRUNED").sum()), "best_completed_mae": float(completed.best_observed_mae.min())}
    stats["epochs_saved"] = stats["nop"]["epochs"] - stats["median"]["epochs"]
    write_json(directory / "metrics.json", {**signature, **stats, "test_evaluated": False})
