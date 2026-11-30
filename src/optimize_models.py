import argparse
import fcntl
import hashlib
import json
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from pharmalab.dl.source import ExperimentSource
from pharmalab.optimization.candidates import load_previous_results, select_candidates
from pharmalab.schema import PROJECT_ROOT


BLOCKS = {
    "ablation": ("ablation", "run_ablation_stage"),
    "learning-curves": ("learning_curves", "run_learning_curves"),
    "robustness": ("learning_curves", "run_robustness"),
    "explain": ("explainability", "run_explainability"),
    "ensemble": ("ensemble", "run_ensemble"),
    "uncertainty": ("uncertainty", "run_uncertainty"),
    "bootstrap": ("bootstrap", "run_bootstrap"),
    "report": ("ranking", "write_report"),
}
DEFAULT_CONFIG = PROJECT_ROOT / "configs/optimization.json"


def configuration(path, seed=None):
    config = json.loads(path.read_bytes())
    if (config["split_method"] != "hybrid_scaffold" or config["allow_test_evaluation"] is not False
            or config["primary_metric"] != "mae" or config["cv_folds"] != 3
            or config["candidate_selection"]["use_cv_metrics"] is not True):
        raise ValueError("Нужны три фолда Train протокола hybrid_scaffold, метрика MAE и закрытый Test")
    standard = json.loads(DEFAULT_CONFIG.read_bytes())
    if config != standard and config["experiment_version"] == standard["experiment_version"]:
        raise ValueError("Изменённые параметры эксперимента требуют новой версии конфигурации")
    if seed is not None:
        for section in ("search", "bootstrap", "learning_curves"):
            config[section]["seed"] = seed
    search = config["search"]
    if (search["sampler"] != "tpe" or search["direction"] != "minimize" or search["parallel_trials"] != 1
            or search["pruning_enabled"] is not False or not 0 <= search["seed"] < 2**32
            or not 1 <= search["startup_trials"] <= search["trials_per_candidate"]):
        raise ValueError("Конфигурация основного TPE-поиска расходится с протоколом")
    return config


def _atomic_text(path, text):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        draft = Path(f.name)
        try:
            f.write(text)
        except BaseException:
            draft.unlink(missing_ok=True)
            raise
    draft.replace(path)


@contextmanager
def _lock(path, *, wait=False):
    with path.open("a") as stream:
        operation = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(stream, operation)
        yield


def bind_protocol(config, source, artifacts):
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    identity = dict(source.provenance, config_sha256=hashlib.sha256(payload).hexdigest(),
                    experiment_version=config["experiment_version"], test_evaluated=False)
    path = artifacts / "protocol.json"
    with _lock(artifacts / ".protocol.lock", wait=True):
        if path.exists() and json.loads(path.read_bytes()) != identity:
            raise ValueError("Данные или политика эксперимента изменились. Для нового опыта укажите отдельный --output-dir")
        if not path.exists():
            _atomic_text(path, json.dumps(identity, indent=2) + "\n")


def freeze_candidates(config, reports):
    chosen = select_candidates(load_previous_results(), config["candidate_selection"]["max_candidates"])
    file = reports / "selected_candidates.csv"
    content = chosen.to_csv(index=False)
    if file.exists() and file.read_text() != content:
        raise ValueError("Ранее зафиксированный состав кандидатов изменился")
    if not file.exists():
        _atomic_text(file, content)
    return chosen


def smoke_study(source, seed):
    from functools import partial

    import numpy as np
    from pharmalab.optimization.objectives import classical_objective
    from pharmalab.optimization.tuner import create_study, run_optimization

    x, y, ids = source.training_arrays("descriptors")
    groups = [held[:24] for _, held in source.folds]
    rows = np.concatenate(groups)
    fold_ids = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    folds = [(np.flatnonzero(fold_ids != i), np.flatnonzero(fold_ids == i)) for i in range(len(groups))]
    objective = partial(classical_objective, model_name="ridge", feature_set="descriptors", cv_folds=folds,
                        arrays=(x[rows], y[rows], ids[rows]), seed=seed)
    with TemporaryDirectory() as temp:
        path = str(Path(temp) / "smoke.db")
        study = create_study("smoke", path, seed)
        result = run_optimization(study, objective, 1)
        reopened = create_study("smoke", path, seed)
        if len(reopened.trials) != 1 or reopened.best_value != result["value"]:
            raise RuntimeError("Проверка записи эксперимента в SQLite не прошла")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Исследование растворимости на фиксированных структурных фолдах")
    parser.add_argument("--mode", choices=("smoke", "select", "tune", *BLOCKS), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Корень каталогов artifacts/optimization и reports/optimization")
    parser.add_argument("--model", default="all", help="Имя выбранной модели для режима tune")
    args = parser.parse_args(argv)
    if args.model != "all" and args.mode != "tune":
        parser.error("--model применяется в режиме tune")
    config = configuration(args.config, args.seed)
    output = PROJECT_ROOT if args.output_dir is None else args.output_dir.resolve()
    artifacts, reports = output / "artifacts/optimization", output / "reports/optimization"
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    source = ExperimentSource()
    bind_protocol(config, source, artifacts)
    with _lock(artifacts / f".{args.mode}.lock"):
        if args.mode in ("select", "smoke", "tune"):
            selected = freeze_candidates(config, reports)
            if args.mode == "smoke":
                import optuna
                import shap
                smoke_study(source, config["search"]["seed"])
                x, y, ids = source.training_arrays("combined")
                print(f"Train: {len(ids)} | Features: {x.shape[1]} | Folds: {len(source.folds)} | "
                      f"Optuna: {optuna.__version__} | SHAP: {shap.__version__}")
                if x.shape != (len(y), 2065) or len(y) != len(ids):
                    raise ValueError("Матрица Train расходится с ожидаемым контрактом")
            if args.mode == "tune":
                if args.model != "all" and args.model not in set(selected.model_name):
                    parser.error(f"Модель {args.model} не входит в зафиксированный состав")
                from pharmalab.optimization.tuner import tune_candidates
                tune_candidates(selected, config, artifacts, reports, model=args.model, resume=args.resume)
            else:
                print(selected[["model_name", "feature_set", "cv_mae_mean"]].to_string(index=False))
        else:
            if not (reports / "selected_candidates.csv").is_file():
                raise ValueError("Для этого режима нужно сначала выполнить --mode select")
            module, entry = BLOCKS[args.mode]
            getattr(import_module(f"pharmalab.optimization.{module}"), entry)(config, artifacts, reports)
    print(f"{args.mode}: завершено. Test закрыт.")


if __name__ == "__main__":
    main()
