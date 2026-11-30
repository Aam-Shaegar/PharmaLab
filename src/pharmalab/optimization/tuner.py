import fcntl
import hashlib
import json
import warnings
from functools import partial
from pathlib import Path

import optuna
from optuna.trial import TrialState
from sklearn.exceptions import ConvergenceWarning

from ..dl.source import ExperimentSource
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path
from .objectives import classical_objective


def create_study(study_name: str, storage_path: str, seed: int, *, startup_trials=5, pruner=None):
    path = Path(storage_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return optuna.create_study(study_name=study_name, storage=f"sqlite:///{path}",
                               sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup_trials),
                               pruner=optuna.pruners.NopPruner() if pruner is None else pruner,
                               direction="minimize", load_if_exists=True)


def _record_warnings(trial, objective):
    records = []
    with warnings.catch_warnings():
        warnings.simplefilter("always", ConvergenceWarning)
        previous = warnings.showwarning

        def report(message, category, filename, lineno, file=None, line=None):
            if issubclass(category, ConvergenceWarning):
                records.append({"fold": len(trial.user_attrs.get("folds", [])), "message": str(message)})
            previous(message, category, filename, lineno, file, line)

        warnings.showwarning = report
        try:
            return objective(trial)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            raise
        finally:
            trial.set_user_attr("convergence_warnings", records)


def run_optimization(study, objective, n_trials: int) -> dict:
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("Число trials должно быть положительным")
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)
    finished = sum(t.state.is_finished() for t in study.get_trials(deepcopy=False))
    if finished > n_trials:
        raise ValueError("История исследования превышает заданный бюджет")
    if n_trials > finished:
        study.optimize(partial(_record_warnings, objective=objective), n_trials=n_trials - finished, n_jobs=1, catch=(FloatingPointError, ValueError))
    if not study.get_trials(states=(TrialState.COMPLETE,)):
        raise RuntimeError(f"Исследование {study.study_name} не содержит успешных попыток")
    return {"best_number": study.best_trial.number, "value": study.best_value, "params": study.best_params}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def previous_parameters(row):
    directory = (PROJECT_ROOT / row["artifact_path"]).parent
    if not row["model_name"].startswith("mlp_"):
        return json.loads((directory / "best_params.json").read_bytes())
    config = json.loads((PROJECT_ROOT / "configs/mlp.json").read_bytes())
    metadata = json.loads((directory / "metadata.json").read_bytes())
    params = {"learning_rate": config["optimizer"]["learning_rate"], "weight_decay": config["optimizer"]["weight_decay"],
              "batch_size": config["training"]["batch_size"], "dropout": config["dropout"], "activation": config["activation"],
              "loss": metadata["loss_function"]}
    if params["loss"] == "huber":
        params["huber_delta"] = config["huber_delta"]
    return params


def enqueue_previous(study, row):
    from optuna.trial import FixedTrial
    from .search_spaces import suggest_parameters

    params = previous_parameters(row)
    name = row["model_name"]
    if not name.startswith("mlp_"):
        from ..ml.model_registry import get_model
        params = get_model(name, params).get_params()
    try:
        fixed = FixedTrial(params)
        suggested = suggest_parameters(fixed, name)
        for key, distribution in fixed.distributions.items():
            if not distribution._contains(distribution.to_internal_repr(suggested[key])):
                return False
        if any(params.get(k) != v for k, v in suggested.items()):
            return False
    except (ValueError, TypeError, KeyError):
        return False
    study.enqueue_trial(fixed.params, user_attrs={"previous_configuration": True})
    return True


def run_search(row, config, artifacts, resume):
    from . import objectives, search_spaces

    name, features = row["model_name"], row["feature_set"]
    source = ExperimentSource()
    seed = config["search"]["seed"]
    previous_dir = (PROJECT_ROOT / row["artifact_path"]).parent
    signature = {**source.provenance, "protocol_sha256": _digest(config),
                 "previous_metadata_sha256": sha256_path(previous_dir / "metadata.json"),
                 "previous_model_sha256": sha256_path(PROJECT_ROOT / row["artifact_path"]),
                 "objective_sha256": sha256_path(Path(objectives.__file__)),
                 "space_sha256": sha256_path(Path(search_spaces.__file__)), "optuna_version": optuna.__version__,
                 "model": name, "features": features, "test_evaluated": False}
    directory = artifacts / name
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study = create_study(name, str(artifacts / "studies.db"), seed, startup_trials=config["search"]["startup_trials"])
        previous = study.user_attrs.get("signature")
        if previous is not None and previous != signature:
            raise ValueError(f"Версии данных или протокола исследования {name} изменились")
        if study.trials and not resume:
            raise FileExistsError(f"Для продолжения {name} укажите --resume")
        study.set_user_attr("signature", signature)
        if not study.trials:
            enqueue_previous(study, row)
        arrays = source.training_arrays(features)
        result = run_optimization(study, partial(classical_objective, model_name=name, feature_set=features,
                                                 cv_folds=source.folds, arrays=arrays, seed=seed,
                                                 predictions_dir=directory / "trial_oof"),
                                  config["search"]["trials_per_candidate"])
        study.trials_dataframe().to_csv(directory / "trials.csv", index=False)
        return result


def _run_candidate(row, config, artifacts, reports, resume):
    run_search(row, config, artifacts, resume)
    from .tuning_report import finalize_candidate
    finalize_candidate(row, config, artifacts, reports, resume)
    if row["model_name"].startswith("mlp_"):
        from .pruning import run_pruning
        run_pruning(row, config, artifacts, reports, resume)


def tune_candidates(candidates, config, artifacts, reports, *, model="all", resume=False):
    from joblib.externals.loky import ProcessPoolExecutor
    from joblib.externals.loky.backend import get_context

    artifacts, reports = Path(artifacts).resolve(), Path(reports).resolve()
    rows = candidates if model == "all" else candidates.loc[candidates.model_name.eq(model)]
    if rows.empty:
        raise ValueError(f"Кандидат не найден: {model}")
    for row in rows.to_dict("records"):
        with ProcessPoolExecutor(max_workers=1, context=get_context("loky")) as worker:
            worker.submit(_run_candidate, row, config, artifacts, reports, resume).result()
