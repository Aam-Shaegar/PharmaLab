import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..ml.metrics import calculate_metrics
from ..ml.model_registry import experiment_matrix
from ..ml.report import DIAGNOSTIC, SCORE_FIELDS, TIE_BREAK, _predictions, _records, validation_context
from ..schema import PROJECT_ROOT
from ..split_files import sha256_path
from .device_benchmark import choose_device
from .report_figures import cost_figures, learning_curves, validation_figures


ARCHITECTURES = ("small", "medium", "large")
FEATURE_SETS = ("descriptors", "morgan", "combined")
LOSSES = ("mse", "huber")


def _json(path: Path):
    return json.loads(path.read_bytes())


def _check_metrics(saved, computed):
    for name, expected in computed.items():
        if not np.isclose(saved[name], expected, rtol=1e-7, atol=1e-8):
            raise ValueError(f"{name}: в артефакте {saved[name]}, из прогнозов {expected}")


def _history(path, samples, best_epoch=None):
    history = pd.read_csv(path)
    training = ["train_loss", "train_online_mae", "learning_rate", "mean_gradient_norm", "max_gradient_norm",
                "gradient_clip_count", "optimizer_steps", "epoch_time_seconds"]
    validation = ["validation_loss", "validation_mae", "validation_rmse", "validation_r2"]
    if (history.empty or not np.array_equal(history.epoch, np.arange(1, len(history) + 1))
            or not history.samples_processed.eq(samples).all() or not np.isfinite(history[training]).all().all()
            or history[training].lt(0).any().any() or not history.optimizer_steps.gt(0).all()
            or history.gradient_clip_count.gt(history.optimizer_steps).any()):
        raise ValueError(f"Нарушена история обучения {path}")
    if best_epoch is None:
        if history[validation].notna().any().any():
            raise ValueError(f"Финальная история содержит метрики Validation: {path}")
    elif (not np.isfinite(history[validation]).all().all()
          or history.loc[history.validation_mae.idxmin(), "epoch"] != best_epoch):
        raise ValueError(f"Лучшая эпоха расходится с минимумом MAE: {path}")
    history["clip_frequency"] = history.gradient_clip_count / history.optimizer_steps
    return history


def _fold_assignments(path: Path, target: pd.Series):
    folds = pd.read_csv(path).set_index("row_id")
    if (not folds.index.is_unique or not folds.index.sort_values().equals(target.index.sort_values())
            or not pd.api.types.is_integer_dtype(folds.cv_fold) or folds.structural_group_id.isna().any()
            or set(folds.cv_fold) != {0, 1, 2}
            or not folds.groupby("structural_group_id").cv_fold.nunique().eq(1).all()):
        raise ValueError("Фолды должны один раз покрыть Train с изоляцией структурных групп")
    return folds.cv_fold.loc[target.index]


def _cv_result(path, architecture, feature_set, loss, train, folds):
    record = {"architecture": architecture, "feature_set": feature_set, "loss_function": loss}
    failed = next((p for p in (path / "failure.json", *sorted(path.glob("fold_*/failure.json"))) if p.is_file()), None)
    if failed:
        return {**record, "status": "failed", "error": _json(failed)["error"]}, {}, None
    maes, rmses, best_epochs, charts, predictions = [], [], [], {}, []
    for fold in (0, 1, 2):
        directory = path / f"fold_{fold}"
        metrics = _json(directory / "metrics.json")
        digests = _json(directory / "metadata.json")["output_sha256"]
        for name in ("metrics.json", "training_history.csv", "validation_predictions.csv"):
            if sha256_path(directory / name) != digests[name]:
                raise ValueError(f"Контрольная сумма расходится с сохранённым фолдом: {directory / name}")
        expected = train[folds.eq(fold)]
        frame = _predictions(directory / "validation_predictions.csv", expected)
        measured = calculate_metrics(expected.to_numpy(), frame.predicted_logs.to_numpy())
        _check_metrics(metrics, measured)
        best = metrics["best_epoch"]
        history = _history(directory / "training_history.csv", len(train) - len(expected), best)
        if metrics["fold_index"] != fold or metrics["epochs_trained"] != len(history):
            raise ValueError(f"Номер фолда или число эпох расходится с историей: {directory}")
        charts[fold] = history, best
        maes.append(measured["mae"])
        rmses.append(measured["rmse"])
        best_epochs.append(best)
        predictions.append(frame.predicted_logs)
        record.update({f"fold_{fold}_mae": maes[-1], f"fold_{fold}_rmse": rmses[-1], f"fold_{fold}_best_epoch": best,
                       f"fold_{fold}_epochs": len(history), f"fold_{fold}_rows": len(expected)})
    joined = pd.concat(predictions, verify_integrity=True).loc[train.index]
    oof = _predictions(path / "oof_predictions.csv", train)
    if not np.array_equal(joined, oof.predicted_logs):
        raise ValueError(f"OOF расходится с сохранёнными прогнозами фолдов: {path}")
    scores = {"cv_mae_mean": np.mean(maes), "cv_mae_std": np.std(maes), "cv_rmse_mean": np.mean(rmses),
              "oof_mae": oof.absolute_error.mean(), "refit_epochs": int(np.median(best_epochs))}
    _check_metrics(_json(path / "metrics.json"), scores)
    return {**record, **scores, "status": "success"}, charts, joined


def _final_result(directory, architecture, features, candidates, winners_oof, train_y, validation, hashes):
    keys = {"model_name": f"mlp_{architecture}", "architecture": architecture, "feature_set": features}
    if (directory / "failure.json").is_file():
        return {**keys, "status": "failed", "error": _json(directory / "failure.json")["error"]}, None
    metadata = _json(directory / "metadata.json")
    if (metadata["architecture"] != architecture or metadata["feature_set"] != features
            or metadata["test_evaluated"] is not False or any(metadata[k] != h for k, h in hashes.items())):
        raise ValueError(f"Нарушено происхождение финальной модели {directory}")
    required = {"model.pt", "preprocessor.joblib", "model_config.json", "metrics.json", "training_history.csv",
                "validation_predictions.csv", "oof_predictions.csv"}
    digests = metadata["output_sha256"]
    if not required.issubset(digests) or metadata["model_sha256"] != digests["model.pt"]:
        raise ValueError(f"Неполный манифест финальной модели {directory}")
    for name in required:
        if sha256_path(directory / name) != digests[name]:
            raise ValueError(f"Контрольная сумма артефакта отличается: {directory / name}")
    available = [c for c in candidates if c["status"] == "success"]
    selected = min(available, key=lambda c: (c["cv_mae_mean"], c["cv_rmse_mean"], LOSSES.index(c["loss_function"])))
    loss = selected["loss_function"]
    best_epochs = [selected[f"fold_{i}_best_epoch"] for i in range(3)]
    if (metadata["loss_function"] != loss or list(metadata["best_epochs"]) != best_epochs
            or selected["refit_epochs"] != metadata["refit_epochs"]):
        raise ValueError(f"Финальная конфигурация расходится с выбором внутри Train: {directory}")
    hist = _history(directory / "training_history.csv", len(train_y))
    if len(hist) != selected["refit_epochs"]:
        raise ValueError(f"Неверное число эпох финального обучения {directory}")
    oof = _predictions(directory / "oof_predictions.csv", train_y)
    if not np.array_equal(oof.predicted_logs, winners_oof[loss]):
        raise ValueError(f"OOF финального кандидата расходится с выбранной функцией потерь: {directory}")
    predictions = _predictions(directory / "validation_predictions.csv", validation.actual_logs)
    metrics = _json(directory / "metrics.json")
    mapping = {"mae": "validation_mae", "rmse": "validation_rmse", "r2": "validation_r2",
               "median_absolute_error": "validation_median_ae", "mean_bias": "validation_bias"}
    measured = calculate_metrics(validation.actual_logs.to_numpy(), predictions.predicted_logs.to_numpy())
    _check_metrics(metrics, {mapping[k]: v for k, v in measured.items()})
    _check_metrics(metrics, {k: selected[k] for k in ("cv_mae_mean", "cv_mae_std", "oof_mae")})
    size = sum((directory / name).stat().st_size for name in ("model.pt", "model_config.json", "preprocessor.joblib"))
    config = _json(directory / "model_config.json")
    widths = [config["input_dim"], *config["hidden_dims"], 1]
    parameters = sum((width + 1) * next_width for width, next_width in zip(widths, widths[1:]))
    if (metrics["model_size_bytes"] != size or not np.isfinite([metrics[k] for k in SCORE_FIELDS]).all()
            or metrics["parameter_count"] != parameters or metadata["parameter_count"] != parameters
            or metrics["feature_count"] != config["input_dim"] or metadata["hidden_dims"] != config["hidden_dims"]):
        raise ValueError(f"Некорректные показатели финальной модели {directory}")
    return {**keys, **{k: metrics[k] for k in SCORE_FIELDS}, "loss_function": loss,
            "parameter_count": metadata["parameter_count"], "feature_count": metrics["feature_count"],
            "refit_epochs": metadata["refit_epochs"], "training_device": metadata["device"],
            "config_sha256": metadata["config_sha256"], "git_commit": metadata["git_commit"],
            "random_seed": metadata["random_seed"],
            "status": "success"}, predictions.join(validation.nearest_train_similarity)


def _classical(root, validation, train_y):
    table = pd.read_csv(root / "reports/classical/leaderboard.csv")
    pairs = experiment_matrix()
    if len(table) != len(pairs) or set(zip(table.model_name, table.feature_set)) != set(pairs):
        raise ValueError("Состав классических моделей расходится с матрицей этапа 10")
    runs = {(root / row.artifact_path).parents[2] for row in table.itertuples() if row.status == "success"}
    if len(runs) != 1:
        raise ValueError("Для сравнительного отчёта требуется один классический эксперимент")
    records, _ = _records(runs.pop(), pairs, validation, train_y, root)
    original = table.set_index(["model_name", "feature_set"])
    for row in records:
        previous = original.loc[row["model_name"], row["feature_set"]]
        if row["status"] != previous.status:
            raise ValueError("Изменился статус классической модели")
        if previous.status == "success":
            _check_metrics(row, previous[list(SCORE_FIELDS)].to_dict())
    return table


def comparison_tables(cv, mlp, classical):
    mlp = mlp.reindex(columns=mlp.columns.union([*SCORE_FIELDS, "loss_function"], sort=False))
    cv = cv.reindex(columns=cv.columns.union(["cv_mae_mean"], sort=False))
    ok = mlp[mlp.status.eq("success")].sort_values(TIE_BREAK)
    failed = mlp[~mlp.status.eq("success")]
    leaderboard = pd.concat([ok, failed], ignore_index=True)
    combined = pd.concat([classical.assign(family="classical"), leaderboard.assign(family="mlp")], ignore_index=True)
    combined["selection_eligible"] = combined.status.eq("success") & combined.model_name.ne(DIAGNOSTIC)
    combined = combined.sort_values(["selection_eligible", *TIE_BREAK], ascending=[False, *[True] * len(TIE_BREAK)])
    combined["rank"] = pd.array(np.where(combined.selection_eligible, np.arange(1, len(combined) + 1), np.nan),
                                 dtype="Int64")
    dummy = combined.loc[combined.model_name.eq("dummy_median") & combined.selection_eligible, "validation_mae"]
    if len(dummy) == 1 and dummy.iloc[0] > 0:
        combined["improvement_over_dummy_percent"] = 100 * (1 - combined.validation_mae / dummy.iloc[0])
    results = {"cv_results": cv, "leaderboard": leaderboard, "comparison_with_classical": combined}
    for field in ("architecture", "feature_set"):
        summary = ok.groupby(field).agg(configurations=("validation_mae", "size"), mean_validation_mae=("validation_mae", "mean"),
                                        best_validation_mae=("validation_mae", "min"), mean_oof_mae=("oof_mae", "mean"),
                                        mean_fit_time_seconds=("fit_time_seconds", "mean")).reset_index()
        best = ok.drop_duplicates(field)[[field, "architecture" if field == "feature_set" else "feature_set", "loss_function"]]
        results[f"{field}_comparison"] = summary.merge(best, on=field, validate="one_to_one")
    loss = cv.pivot(index=["architecture", "feature_set"], columns="loss_function", values="cv_mae_mean").reindex(columns=LOSSES)
    loss = loss.rename(columns={name: f"{name}_cv_mae" for name in LOSSES})
    loss["huber_minus_mse"] = loss.huber_cv_mae - loss.mse_cv_mae
    selected = leaderboard[["architecture", "feature_set", "loss_function"]].rename(columns={"loss_function": "selected_loss"})
    results["loss_function_comparison"] = loss.reset_index().merge(selected, on=["architecture", "feature_set"], validate="one_to_one")
    return results


def _conclusions(tables, devices, n_train, n_val):
    models = tables["leaderboard"].query("status == 'success'")
    ranked = tables["comparison_with_classical"].query("selection_eligible")
    losses = tables["loss_function_comparison"].dropna(subset=["huber_minus_mse"])
    successful_cv = tables["cv_results"].status.eq("success").sum()
    lines = ["# Нейронные сети для прогноза водной растворимости", "",
             f"В групповую кросс-валидацию вошли {n_train} молекул Train. Завершены {successful_cv} из 18 "
             f"комбинаций архитектуры, признаков и функции потерь. Для сравнения на {n_val} молекулах Validation "
             f"доступны {len(models)} из девяти MLP. У всех кандидатов совпадают идентификаторы молекул и исходные LogS. "
             "Test сохранён для независимой оценки после выбора модели.", ""]
    if not models.empty:
        best = models.iloc[0]
        placement = ranked[(ranked.model_name == best.model_name) & (ranked.feature_set == best.feature_set)].iloc[0]
        lines += [f"Лучшая MLP по Validation MAE — {best.architecture} на {best.feature_set} с {best.loss_function.upper()}. "
                  f"MAE равна {best.validation_mae:.3f} LogS, RMSE — {best.validation_rmse:.3f} LogS, R² — "
                  f"{best.validation_r2:.3f}. Место в общем рейтинге — {placement['rank']} из {len(ranked)}. "
                  f"MAE на Train после обучения в режиме eval — {best.train_mae:.3f}, "
                  f"на объединённых прогнозах контрольных фолдов — {best.oof_mae:.3f} LogS. "
                  "На этих же фолдах выбирали функцию потерь и эпоху остановки.", "",
                  "## Архитектура и входные признаки", "",
                  "| Признаки | Small MAE | Medium MAE | Large MAE |",
                  "| --- | ---: | ---: | ---: |"]
        grid = models.pivot(index="feature_set", columns="architecture", values="validation_mae").reindex(
            index=FEATURE_SETS, columns=ARCHITECTURES)
        for name, row in grid.iterrows():
            cells = [f"{value:.3f}" if pd.notna(value) else "—" for value in row]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        full = grid.dropna()
        if not full.empty:
            lines += ["", f"При переходе с Small на Large ошибка уменьшилась для "
                      f"{(full.large < full.small).sum()} из {len(full)} наборов признаков. "
                      f"Последовательное снижение на обоих шагах наблюдалось в "
                      f"{((full.small > full.medium) & (full.medium > full.large)).sum()} случаях."]
        paired = grid.dropna(axis="columns")
        if not paired.empty:
            d, m, c = (paired.loc[name] for name in FEATURE_SETS)
            lines += ["", f"Morgan дал меньшую MAE, чем дескрипторы, для {(m < d).sum()} из {len(d)} архитектур. "
                      f"Добавление дескрипторов к Morgan снизило MAE у {(c < m).sum()} из {len(m)} архитектур. "
                      f"Средняя парная разница Combined − Morgan составила {(c - m).mean():+.3f} LogS."]
        lines += ["", "## Функция потерь", ""]
        if not losses.empty:
            lines += [f"Huber выбрана в {losses.selected_loss.eq('huber').sum()} из {len(losses)} "
                      f"пар с результатами обеих функций. Средняя разница MAE на контрольных фолдах "
                      f"(Huber − MSE) — {losses.huber_minus_mse.mean():+.3f} LogS, диапазон — "
                      f"от {losses.huber_minus_mse.min():+.3f} до {losses.huber_minus_mse.max():+.3f}. "
                      "MAE измерена в одной шкале для обеих функций."]
        lines += ["", "## Сравнение с классическими моделями", "",
                  "| Модель | Признаки | MAE Validation, LogS | Обучение на Train, с | Прогноз на CPU, мс¹ | Размер, МиБ |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        classic = ranked[ranked.family.eq("classical")]
        groups = [classic, classic[classic.model_name.eq("ridge")],
                  classic[classic.model_name.isin(["gradient_boosting", "xgboost", "catboost", "lightgbm"])],
                  classic[classic.model_name.eq("tanimoto_knn")]]
        comparisons = pd.DataFrame([best, *(g.iloc[0] for g in groups if len(g))])
        for row in comparisons.drop_duplicates(["model_name", "feature_set"]).itertuples():
            lines.append(f"| {row.model_name} | {row.feature_set} | {row.validation_mae:.3f} | "
                         f"{row.fit_time_seconds:.2f} | {row.inference_median_ms:.3f} | {row.model_size_bytes / 2**20:.3f} |")
        lines += ["", "¹ Медиана одиночного прогноза на CPU по готовым признакам, включая преобразование входа. "
                  "После десяти разогревочных запросов выполнено сто измерений. Размер включает файлы, "
                  "необходимые для инференса. Время обучения относится к финальному обучению на всём Train."]
        ridge = groups[1][["feature_set", "validation_mae"]].rename(columns={"validation_mae": "ridge_mae"})
        matched = models.merge(ridge, on="feature_set", validate="many_to_one")
        if len(matched):
            lines += ["", f"При одинаковых входных признаках MLP превзошла Ridge по MAE в "
                      f"{(matched.validation_mae < matched.ridge_mae).sum()} из {len(matched)} сравнений."]
        for label, group in zip(("лучшим бустингом", "поиском аналогов Tanimoto KNN"), groups[2:]):
            if len(group):
                difference = best.validation_mae - group.iloc[0].validation_mae
                lines += [f"В сравнении с {label} разница MAE (MLP − соперник) составила {difference:+.3f} LogS."]
        if not classic.empty:
            other = classic.iloc[0]
            lines += ["", f"Разница MAE лучшей MLP и лучшей классической модели ({other.model_name}) "
                      f"составила {best.validation_mae - other.validation_mae:+.3f} LogS. "
                      f"У MLP {best.parameter_count:,} обучаемых параметров. Для неё "
                      f"потребовалось {best.refit_epochs} эпох на {best.training_device.upper()}. "
                      "Сравнение затрат относится к текущим устройствам и настройкам потоков."]
    lines += ["", "## Выбор устройства", ""]
    good = devices[devices.status.eq("success")]
    cpu = good[good.device.eq("cpu")].set_index("repeat").median_epoch_seconds
    mps = good[good.device.eq("mps")].set_index("repeat").median_epoch_seconds
    chosen = devices.selected_device.iloc[0]
    lines += [f"Для Medium на Combined медиана времени эпохи CPU составила {cpu.median():.3f} с. "
              "В каждом повторе измеряли последние восемь из десяти эпох."]
    if len(mps) == 3:
        ratio = cpu / mps
        lines += [f"На MPS медиана составила {mps.median():.3f} с. Ускорение CPU/MPS в трёх парных повторах "
                  f"составило {', '.join(f'{r:.2f}×' for r in ratio)}."]
    else:
        lines += [f"Получено {len(mps)} из трёх измерений MPS. Данных для оценки устойчивого ускорения недостаточно."]
    lines += [f"Бенчмарк выбрал {chosen.upper()}.", ""]
    return "\n".join(lines)


def _publish_report(draft, output):
    backup = draft.parent / "previous"
    backup.mkdir()
    installed = []
    try:
        for path in sorted(draft.iterdir()):
            destination = output / path.name
            if destination.exists():
                destination.replace(backup / path.name)
            path.replace(destination)
            installed.append(destination)
    except OSError:
        for path in reversed(installed):
            path.replace(draft / path.name)
        for path in backup.iterdir():
            path.replace(output / path.name)
        raise


def write_mlp_report(run_dir: Path, output_dir: Path, *, root: Path = PROJECT_ROOT) -> pd.DataFrame:
    run_dir, output_dir, root = map(Path, (run_dir, output_dir, root))
    validation, _, train = validation_context(root)
    classical = _classical(root, validation, train)
    split = root / "data/processed/splits/hybrid_scaffold"
    manifest = split / "manifest.json"
    folds = _fold_assignments(split / "cv_folds.csv", train)
    hashes = {"dataset_sha256": _json(manifest)["dataset_sha256"], "split_manifest_sha256": sha256_path(manifest),
              "cv_folds_sha256": sha256_path(split / "cv_folds.csv")}
    if hashes["cv_folds_sha256"] != _json(root / "configs/hybrid_scaffold_cv.json")["sha256"]:
        raise ValueError("Фолды отличаются от зафиксированных на этапе 10")
    devices = pd.read_csv(output_dir / "device_benchmark.csv")
    if (devices.empty or not devices.cv_folds_sha256.eq(hashes["cv_folds_sha256"]).all()
            or not devices.selected_device.eq(choose_device(devices)).all()):
        raise ValueError("Протокол сравнения устройств расходится с результатами измерений")
    cv_records, final_records = [], []
    with TemporaryDirectory(dir=output_dir) as temp:
        draft = Path(temp) / "report"
        figures = draft / "figures"
        for architecture, features in product(ARCHITECTURES, FEATURE_SETS):
            path = run_dir / architecture / features
            plots = figures / architecture / features
            plots.mkdir(parents=True)
            candidates, oof = [], {}
            for loss in LOSSES:
                record, histories, predicted = _cv_result(path / "cv" / loss, architecture, features, loss, train, folds)
                candidates.append(record)
                if histories:
                    learning_curves(plots / f"learning_curves_{loss}.png", f"{architecture} · {features} · {loss.upper()}", histories)
                    oof[loss] = predicted
            cv_records.extend(candidates)
            final = path / "final"
            row, errors = _final_result(final, architecture, features, candidates, oof, train, validation, hashes)
            if errors is not None:
                weights = final / "model.pt"
                row["artifact_path"] = str(weights.relative_to(root)) if weights.is_relative_to(root) else str(weights)
                if not devices.config_sha256.eq(row["config_sha256"]).all() or not devices.seed.eq(row["random_seed"]).all():
                    raise ValueError("Измерения устройств и финальная модель относятся к разным экспериментам")
                validation_figures(plots, errors, f"{architecture} · {features} · Validation")
            final_records.append(row)
        mlp = pd.DataFrame(final_records)
        valid = mlp[mlp.status.eq("success")]
        if not valid.empty and len(valid[["git_commit", "config_sha256", "training_device"]].drop_duplicates()) != 1:
            raise ValueError("В отчёте смешаны версии кода, конфигурации или устройства обучения")
        tables = comparison_tables(pd.DataFrame(cv_records), mlp, classical)
        if not valid.empty:
            cost_figures(figures, valid)
        for name, table in tables.items():
            table.to_csv(draft / f"{name}.csv", index=False)
        (draft / "conclusions.md").write_text(_conclusions(tables, devices, len(train), len(validation)), encoding="utf-8")
        _publish_report(draft, output_dir)
    return tables["comparison_with_classical"]
