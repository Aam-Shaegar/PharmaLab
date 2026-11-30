import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from ..dl.source import ExperimentSource
from ..ml.artifacts import load_model, save_model, write_json
from ..ml.development import features_from_smiles
from ..ml.evaluator import benchmark_inference, prediction_table
from ..ml.metrics import calculate_metrics
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path
from .objectives import fit_estimator
from .tuner import previous_parameters


def _path(path):
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def _save_predictor(model, directory, metadata, params):
    directory.mkdir(parents=True, exist_ok=True)
    if not metadata["model_name"].startswith("mlp_"):
        save_model(model, metadata, directory)
        return load_model(directory), "model.joblib"
    import torch
    from ..dl.experiment import load_predictor

    config = json.loads((PROJECT_ROOT / "configs/mlp.json").read_bytes())
    model_config = {"input_dim": metadata["feature_count"], "hidden_dims": config["architectures"][metadata["model_name"][4:]],
                    "dropout": params["dropout"], "activation": params["activation"]}
    torch.save(model.model.state_dict(), directory / "model.pt")
    write_json(directory / "model_config.json", model_config)
    joblib.dump(model.preprocessor, directory / "preprocessor.joblib")
    hashes = {p.name: sha256_path(p) for p in directory.iterdir()}
    write_json(directory / "metadata.json", {**metadata, "model_sha256": hashes["model.pt"], "output_sha256": hashes})
    return load_predictor(directory), "model.pt"


def _fit_best(row, config, source, trial, root, draft, destination):
    name, features = row["model_name"], row["feature_set"]
    X, y, ids = source.training_arrays(features)
    with np.load(root / "trial_oof" / f"{trial.number}.npz", allow_pickle=False) as data:
        expected = np.full(len(y), -1, dtype=np.int64)
        for fold, (_, hold) in enumerate(source.folds):
            expected[hold] = fold
        if not np.array_equal(data["row_ids"], ids) or not np.array_equal(data["cv_fold"], expected):
            raise ValueError("Строки сохранённых OOF-прогнозов расходятся с фолдами")
        oof = prediction_table(ids, y, data["predicted_logs"]).assign(cv_fold=expected)
    attrs = trial.user_attrs
    for fold in attrs["folds"]:
        held = oof.loc[oof.cv_fold.eq(fold["fold"])]
        scores = calculate_metrics(held.actual_logs, held.predicted_logs)
        if any(not np.isclose(scores[key], fold[key], rtol=1e-12, atol=1e-12) for key in ("mae", "rmse")):
            raise ValueError("Метрики сохранённого OOF расходятся с историей trial")
    oof.to_csv(draft / "oof_predictions.csv", index=False)
    params = attrs["parameters"]
    epochs = int(np.median(attrs["best_epochs"])) if attrs["best_epochs"] else None
    seed = config["search"]["seed"]
    metadata = {**source.provenance, "model_name": name, "feature_set": features, "feature_count": X.shape[1],
                "random_seed": seed, "cpu_threads": 4, "test_evaluated": False, "best_trial": trial.number,
                "source": "hpo", "optimization_method": "optuna_tpe"}
    start = perf_counter()
    with threadpool_limits(limits=4):
        model, _ = fit_estimator(name, features, params, X, y, ids, seed=seed, epochs=epochs)
        fit_time = perf_counter() - start
        restored, filename = _save_predictor(model, draft / "model", metadata, params)
        VX, vy, val_ids = source._load("validation", features)
        vp = model.predict(VX)
        np.testing.assert_allclose(restored.predict(VX), vp, rtol=1e-6, atol=1e-6)
        val = prediction_table(val_ids, vy, vp)
        val.to_csv(draft / "validation_predictions.csv", index=False)
        val_metrics = calculate_metrics(vy, vp)
        smiles = source.rows["validation"].loc[val_ids, "canonical_smiles"].to_numpy()[:100]
        latency = benchmark_inference(restored, VX[:100])
        raw_latency = benchmark_inference(restored, smiles, transform=lambda s: features_from_smiles(s, features))
        train_mae = calculate_metrics(y, model.predict(X))["mae"]
    cv = {k: attrs[k] for k in ("cv_mae_mean", "cv_mae_std", "cv_rmse_mean", "oof_mae", "folds", "best_epochs")}
    metrics = {**metadata, **cv, "status": "success", "train_mae": train_mae,
               "validation_mae": val_metrics["mae"], "validation_rmse": val_metrics["rmse"], "validation_r2": val_metrics["r2"],
               "validation_bias": val_metrics["mean_bias"], "validation_median_ae": val_metrics["median_absolute_error"],
               "generalization_gap": val_metrics["mae"] - train_mae, "fit_time_seconds": fit_time,
               "inference_median_ms": latency["single_median_ms"], "inference_p95_ms": latency["single_p95_ms"],
               "smiles_inference_median_ms": raw_latency["single_median_ms"], "smiles_inference_p95_ms": raw_latency["single_p95_ms"],
               "model_size_bytes": sum(p.stat().st_size for p in (draft / "model").iterdir() if p.name != "metadata.json"),
               "artifact_path": _path(destination / "model" / filename)}
    write_json(draft / "metrics.json", metrics)
    write_json(draft / "cv_metrics.json", cv)
    write_json(draft / "best_params.json", {"model_name": name, "feature_set": features, "params": params,
                                           "source": "hpo", "best_epochs": cv["best_epochs"], "refit_epochs": epochs})


def _previous(row, draft, destination):
    artifact = PROJECT_ROOT / row["artifact_path"]
    old = artifact.parent
    old_metadata = json.loads((old / "metadata.json").read_bytes())
    metrics = json.loads((old / "metrics.json").read_bytes())
    hashes = old_metadata["output_sha256"]
    files = ["model.pt", "model_config.json", "preprocessor.joblib"] if artifact.name == "model.pt" else ["model.joblib"]
    (draft / "model").mkdir()
    for name in [*files, "oof_predictions.csv", "validation_predictions.csv"]:
        if sha256_path(old / name) != hashes[name]:
            raise ValueError(f"Изменился исходный артефакт: {old / name}")
        shutil.copyfile(old / name, (draft / "model" if name in files else draft) / name)
    write_json(draft / "model/metadata.json", {**old_metadata, "output_sha256": {k: hashes[k] for k in files}})
    table = pd.read_csv(draft / "oof_predictions.csv", converters={"actual_logs": float, "predicted_logs": float})
    cv_folds = []
    for i, data in table.groupby("cv_fold"):
        scores = calculate_metrics(data.actual_logs, data.predicted_logs)
        cv_folds.append({"fold": int(i), "mae": scores["mae"], "rmse": scores["rmse"]})
    cv = {k: metrics[k] for k in ("cv_mae_mean", "cv_mae_std", "oof_mae")}
    cv.update(cv_rmse_mean=row["cv_rmse_mean"], folds=cv_folds, best_epochs=old_metadata.get("best_epochs", []))
    write_json(draft / "cv_metrics.json", cv)
    params = {"model_name": row["model_name"], "feature_set": row["feature_set"], "params": previous_parameters(row),
              "source": "previous", "best_epochs": cv["best_epochs"], "refit_epochs": old_metadata.get("refit_epochs")}
    write_json(draft / "best_params.json", params)
    write_json(draft / "metrics.json", {**metrics, **cv, "source": "previous", "optimization_method": "retained_previous",
                                        "artifact_path": _path(destination / "model" / artifact.name), "test_evaluated": False})


def _seal(draft, provenance):
    files = {str(p.relative_to(draft)): sha256_path(p) for p in draft.rglob("*") if p.is_file()}
    write_json(draft / "metadata.json", {**provenance, "output_sha256": files, "test_evaluated": False})


def _publish(draft, out):
    out.mkdir(exist_ok=True, parents=True)
    for name in sorted((p.name for p in draft.iterdir()), key=lambda n: n == "metadata.json"):
        path = draft / name
        if path.is_dir() and (out / name).exists():
            for child in path.iterdir():
                child.replace(out / name / child.name)
            path.rmdir()
        else:
            path.replace(out / name)


def finalize_candidate(row, config, artifacts, reports, resume):
    name = row["model_name"]
    study = optuna.load_study(study_name=name, storage=f"sqlite:///{artifacts / 'studies.db'}")
    if len(study.trials) != config["search"]["trials_per_candidate"] or not all(t.state.is_finished() for t in study.trials):
        raise ValueError(f"Бюджет поиска ещё не завершён: {name}")
    trial = study.best_trial
    source = ExperimentSource()
    directory = artifacts / name
    retained = trial.value >= row["cv_mae_mean"]
    winner = directory / "trial_best" if retained else directory
    signature = {**study.user_attrs["signature"], "best_trial": trial.number, "best_value": trial.value,
                 "previous_cv_mae_mean": row["cv_mae_mean"], "retained_previous": retained}
    existing = directory / "metadata.json"
    if existing.exists():
        data = json.loads(existing.read_bytes())
        if not resume or any(data.get(k) != value for k, value in signature.items()):
            raise ValueError(f"Для итогов {name} нужны исходные данные, параметры и --resume")
        for target in {directory, winner}:
            hashes = json.loads((target / "metadata.json").read_bytes())["output_sha256"]
            if any(sha256_path(target / key) != digest for key, digest in hashes.items()):
                raise ValueError(f"Изменились сохранённые файлы {target}")
    else:
        with TemporaryDirectory(dir=directory) as temp:
            draft = Path(temp)
            _fit_best(row, config, source, trial, directory, draft, winner)
            _seal(draft, signature)
            _publish(draft, winner)
            if retained:
                _previous(row, draft, directory)
                _seal(draft, signature)
                _publish(draft, directory)
    figure_dir = reports / "tuning" / name
    draw_search(study, row, figure_dir)
    record_convergence(study, directory, figure_dir)


def record_convergence(study, directory, report_directory):
    observed = study.user_attrs.get("observed_convergence_warnings", {})
    records = []
    for trial in study.trials:
        for event in trial.user_attrs.get("convergence_warnings", observed.get(str(trial.number), [])):
            records.append({"trial": trial.number, "fold": event["fold"], "message": event["message"],
                            "is_best_trial": trial.number == study.best_trial.number})
    columns = ["trial", "fold", "message", "is_best_trial"]
    table = pd.DataFrame(records, columns=columns)
    table.to_csv(report_directory / "convergence_warnings.csv", index=False)
    count = table.groupby("trial").size()
    trials = study.trials_dataframe()
    trials["convergence_warning_count"] = trials.number.map(count).fillna(0).astype(int)
    trials.to_csv(directory / "trials.csv", index=False)


def draw_search(study, row, directory):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances

    directory.mkdir(parents=True, exist_ok=True)
    trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    values = np.array([t.value for t in trials])
    steps = [t.number for t in trials]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(steps, values, label="Trial")
    ax.step(steps, np.minimum.accumulate(values), where="post", label="Лучший результат")
    ax.set(xlabel="Номер trial", ylabel="Средняя CV MAE, LogS")
    ax.legend()
    save(fig, "optimization_history")
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(trials) >= 2 and np.ptp(values):
        importance = get_param_importances(study, evaluator=FanovaImportanceEvaluator(seed=study.user_attrs["signature"].get("seed", 42)))
        ax.barh(list(importance)[::-1], list(importance.values())[::-1])
    ax.set_xlabel("Относительная важность fANOVA")
    save(fig, "parameter_importance")
    keys = sorted(set().union(*(t.params for t in trials)))
    fig, axs = plt.subplots((len(keys) + 2) // 3, 3, figsize=(12, 3.4 * ((len(keys) + 2) // 3)), squeeze=False)
    for key, ax in zip(keys, axs.flat):
        chosen = [t for t in trials if key in t.params]
        ax.scatter([t.params[key] for t in chosen], [t.value for t in chosen], s=14)
        ax.set(xlabel=key, ylabel="CV MAE, LogS")
        if getattr(chosen[0].distributions[key], "log", False):
            ax.set_xscale("log")
    for ax in list(axs.flat)[len(keys):]:
        ax.remove()
    save(fig, "slice")
    fig, ax = plt.subplots(figsize=(7, 4))
    scores = study.best_trial.user_attrs["folds"]
    ax.bar([str(s["fold"]) for s in scores], [s["mae"] for s in scores])
    ax.set(xlabel="Структурный фолд", ylabel="MAE, LogS")
    save(fig, "fold_mae")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Исходная", "Лучшая Optuna"], [row["cv_mae_mean"], study.best_value])
    ax.set_ylabel("Средняя CV MAE, LogS")
    save(fig, "previous_vs_optimized")
