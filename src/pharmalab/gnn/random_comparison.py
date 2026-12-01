import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from ..dataset import load_split
from ..ml.artifacts import load_model, save_model
from ..ml.metrics import calculate_metrics
from ..ml.runtime import call_with_model_runtime
from ..split_files import sha256_path, verified_file


METHOD = "parent_grouped_random"


def _selection(protocol):
    candidates = [c for c in protocol["candidate_artifacts"] if "best_classical" in c["roles"]]
    if len(candidates) != 1:
        raise ValueError("Для сравнения нужен один заранее выбранный классический кандидат")
    candidate = candidates[0]
    plan = protocol.get("random_comparison", {})
    if (plan.get("method") != METHOD or plan.get("candidate") != candidate["id"]
            or plan.get("training_scope") != "train_only" or plan.get("refit_same_parameters") is not True):
        raise ValueError("Альтернативный эксперимент расходится с зафиксированным планом")
    for filename in ("model.joblib", "metadata.json"):
        if str(Path(candidate["model_dir"]) / filename) not in candidate["sha256"]:
            raise ValueError(f"В основном протоколе отсутствует {filename} выбранной модели")
    return candidate


def _assignments(processed, manifest):
    path = processed / "splits" / METHOD / "assignments.csv"
    with verified_file(path, manifest["output_sha256"]["assignments.csv"]) as stream:
        frame = pd.read_csv(stream, usecols=["row_id", "parent_group_id", "structural_group_id", "split"])
    if (frame.isna().any().any() or frame.row_id.duplicated().any()
            or set(frame.split) != {"train", "validation", "test"} or len(frame) != manifest["total_rows"]
            or not frame.groupby("parent_group_id").split.nunique().eq(1).all()):
        raise ValueError("Назначения альтернативного разбиения теряют строки или разделяют родительские группы")
    counts = frame.split.value_counts()
    if any(counts[part] != manifest[f"{part}_rows"] for part in counts.index):
        raise ValueError("Размеры групп альтернативного разбиения расходятся с манифестом")
    return frame.set_index("row_id").sort_index()


def _fit(root, candidate, directory, signature, expected_ids):
    source_dir = root / candidate["model_dir"]
    metadata = json.loads((source_dir / "metadata.json").read_bytes())
    original = load_model(source_dir)
    model = clone(original)
    try:
        check_is_fitted(model)
    except NotFittedError:
        pass
    else:
        raise ValueError("При клонировании сохранены обученные параметры модели")
    fingerprint = joblib.hash(model, hash_name="sha1")
    x, y, ids = load_split("train", candidate["feature_set"], METHOD, processed_dir=root / "data/processed")
    if not np.array_equal(ids, expected_ids):
        raise ValueError("Строки обучения расходятся с назначениями parent_grouped_random")
    started = perf_counter()
    with threadpool_limits(limits=metadata.get("cpu_threads", 4)):
        model.fit(x, y)
    elapsed = perf_counter() - started
    save_model(model, {**signature, "model_name": candidate["model_name"], "feature_set": candidate["feature_set"],
                       "feature_count": x.shape[1], "cpu_threads": metadata.get("cpu_threads", 4),
                       "training_scope": "train_only", "refit_same_parameters": True, "train_rows": len(ids),
                       "fit_time_seconds": elapsed, "unfitted_pipeline_sha1": fingerprint}, directory)


def _predict(root, candidate, directory, expected_ids):
    meta = json.loads((directory / "metadata.json").read_bytes())
    model = load_model(directory)
    x, y, ids = load_split("test", candidate["feature_set"], METHOD, processed_dir=root / "data/processed")
    if not np.array_equal(ids, expected_ids):
        raise ValueError("Строки альтернативного Test расходятся с назначениями")
    with threadpool_limits(limits=meta["cpu_threads"]):
        predicted = np.asarray(model.predict(x), dtype=np.float64)
    if predicted.shape != y.shape or not np.isfinite(predicted).all():
        raise ValueError("Альтернативная модель вернула неполный прогноз")
    return pd.DataFrame({"row_id": ids, "y_true": y, "y_pred": predicted})


def _scores(frame):
    scores = calculate_metrics(frame.y_true.to_numpy(), frame.y_pred.to_numpy())
    error = (frame.y_pred - frame.y_true).abs()
    scores["macro_group_mae"] = float(error.groupby(frame.structural_group_id).mean().mean())
    return scores


def _compare(root, candidate, alternate):
    report = root / "reports/final"
    columns = ["row_id", "model_id", "y_true", "y_pred", "structural_group_id"]
    scaffold = pd.read_csv(report / "test_predictions.csv", usecols=columns, converters={"y_true": float, "y_pred": float})
    scaffold = scaffold.loc[scaffold.model_id.eq(candidate["id"])].set_index("row_id").sort_index()
    historical = pd.read_csv(report / "test_leaderboard.csv").set_index("model_id")
    alternative = alternate.set_index("row_id")
    if not all(frame.index.is_unique for frame in (scaffold, historical, alternative)):
        raise ValueError("Повторяются идентификаторы прогнозов или моделей в результатах сравнения")
    prior = historical.loc[candidate["id"]]
    reference = _scores(scaffold)
    if len(scaffold) != prior["count"] or any(not np.isclose(v, prior[k], rtol=1e-10, atol=1e-12)
                                              for k, v in reference.items() if v is not None):
        raise ValueError("Метрики исходного Test расходятся с архивом прогнозов")
    overlap = scaffold.index.intersection(alternative.index)
    if not np.array_equal(scaffold.loc[overlap, "y_true"], alternative.loc[overlap, "y_true"]):
        raise ValueError("Две выборки содержат различные метки общих молекул")
    table = pd.DataFrame([
        {"split_method": "hybrid_scaffold", "model_id": candidate["id"], "test_rows": len(scaffold), **reference},
        {"split_method": METHOD, "model_id": candidate["id"], "test_rows": len(alternative), **_scores(alternative)},
    ])
    table["test_rows_in_common"] = len(overlap)
    table["mae_difference_from_scaffold"] = table.mae - reference["mae"]
    return table


def run_random_comparison(root: Path, config: Path) -> dict:
    from ..optimization.prediction_data import publish_directory
    from .experiment import write_json, write_table
    from .final_evaluation import evaluation_lock, verify_freeze, verify_outputs

    root = Path(root).resolve()
    config = root / config
    main = root / "artifacts/final"
    directory = main / METHOD
    report = root / "reports/final" / METHOD
    with evaluation_lock(main):
        ledger = main / "evaluation_state.json"
        if not ledger.is_file():
            raise ValueError("Сначала требуется завершить основную оценку Test")
        state = json.loads(ledger.read_bytes())
        protocol_digest = sha256_path(config)
        if state.get("phase") != "complete" or state.get("protocol_sha256") != protocol_digest:
            raise ValueError("Основная оценка должна завершиться с тем же протоколом")
        protocol = verify_freeze(root, config)
        required = {"reports/final/test_predictions.csv", "reports/final/test_leaderboard.csv"}
        if not required.issubset(state.get("output_sha256", {})):
            raise ValueError("В основном отчёте отсутствуют зафиксированные метрики или прогнозы")
        verify_outputs(root, state["output_sha256"])
        candidate = _selection(protocol)
        record_path = directory / "state.json"
        record = json.loads(record_path.read_bytes()) if record_path.is_file() else {}
        if record:
            if record["protocol_sha256"] != protocol_digest or record["candidate"] != candidate["id"]:
                raise ValueError("Существующее сравнение выполнено по другому протоколу")
            if record["phase"] not in ("planned", "trained", "observed", "complete"):
                raise ValueError("Неизвестный статус альтернативного сравнения")
            expected = set()
            if record["phase"] != "planned":
                expected.update(str((directory / f).relative_to(root)) for f in ("model.joblib", "metadata.json"))
            if record["phase"] == "complete":
                expected.update(str((report / f).relative_to(root)) for f in ("test_predictions.csv", "comparison.csv", "conclusions.md"))
            if expected != set(record.get("output_sha256", {})):
                raise ValueError("В журнале сравнения отсутствуют контрольные суммы результатов")
            verify_outputs(root, record["output_sha256"])
            if record["phase"] == "complete":
                return record

        processed = root / "data/processed"
        split_file = processed / "splits" / METHOD / "manifest.json"
        scaffold_file = processed / "splits/hybrid_scaffold/manifest.json"
        manifest, scaffold = (json.loads(path.read_bytes()) for path in (split_file, scaffold_file))
        if (manifest["method"] != METHOD or scaffold["method"] != "hybrid_scaffold"
                or any(manifest[k] != scaffold[k] for k in ("dataset_sha256", "features_sha256"))):
            raise ValueError("Сравниваемые разбиения построены на разных исходных данных")
        signature = {"protocol_sha256": protocol_digest, "candidate": candidate["id"], "method": METHOD,
                     "split_manifest_sha256": sha256_path(split_file), "dataset_sha256": manifest["dataset_sha256"],
                     "features_sha256": manifest["features_sha256"],
                     "source_model_sha256": candidate["sha256"][str(Path(candidate["model_dir"]) / "model.joblib")]}
        if record and any(record.get(k) != v for k, v in signature.items()):
            raise ValueError("Изменились параметры незавершённого сравнения")
        if not record:
            record = {**signature, "phase": "planned", "output_sha256": {}}
            write_json(record_path, record)
        assignments = _assignments(processed, manifest)
        backend = candidate["model_name"]
        if record["phase"] == "planned":
            train_ids = assignments.index[assignments.split.eq("train")].to_numpy()
            call_with_model_runtime(backend, _fit, root, candidate, directory, signature, train_ids)
            for name in ("model.joblib", "metadata.json"):
                record["output_sha256"][str((directory / name).relative_to(root))] = sha256_path(directory / name)
            record["phase"] = "trained"
            write_json(record_path, record)
        if record["phase"] == "trained":
            holdout = assignments.loc[assignments.split.eq("test"), ["parent_group_id", "structural_group_id"]]
            predictions = call_with_model_runtime(backend, _predict, root, candidate, directory, holdout.index.to_numpy())
            observations = predictions.join(holdout, on="row_id", validate="one_to_one")
            record.update(phase="observed", observations=observations.to_dict(orient="list"))
            write_json(record_path, record)
        observations = pd.DataFrame(record["observations"])
        table = _compare(root, candidate, observations)
        original, alternative = table.itertuples(index=False)
        with publish_directory(report) as draft:
            table.to_csv(draft / "comparison.csv", index=False)
            write_table(observations.assign(model_id=candidate["id"], absolute_error=(observations.y_pred - observations.y_true).abs()),
                        draft / "test_predictions.csv")
            (draft / "conclusions.md").write_text(
                f"# Сравнение разбиений AqSolDB\n\n"
                f"Для модели `{candidate['id']}` MAE на Hybrid Scaffold Test составила {original.mae:.4f} LogS "
                f"({original.test_rows} молекул). На Parent Grouped Random Test MAE равна {alternative.mae:.4f} LogS "
                f"({alternative.test_rows} молекул). Разность MAE в порядке random минус scaffold составляет "
                f"{alternative.mae_difference_from_scaffold:+.4f} LogS.\n\n"
                f"Архитектура, обработка признаков и гиперпараметры взяты из зафиксированной классической модели. "
                f"Для альтернативного разбиения все обучаемые параметры рассчитаны заново на его Train. При случайном "
                f"разбиении записи одной родительской группы сохраняются вместе. В основной проверке вместе сохраняются "
                f"структурные группы. Общих молекул в двух тестовых выборках — {original.test_rows_in_common}. "
                f"Разность ошибок зависит и от состава обучающих и тестовых наборов. Обе оценки получены на AqSolDB.\n",
                encoding="utf-8",
            )
        record["output_sha256"].update({str(path.relative_to(root)): sha256_path(path) for path in sorted(report.iterdir())})
        record.update(phase="complete", test_rows=len(observations), mae=float(alternative.mae))
        del record["observations"]
        write_json(record_path, record)
        return record
