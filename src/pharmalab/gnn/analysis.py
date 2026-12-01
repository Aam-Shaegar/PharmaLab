import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ..dl.source import ExperimentSource
from ..ml.evaluator import benchmark_inference
from ..ml.metrics import calculate_metrics
from ..report_files import publish_report_files
from ..split_files import verified_file
from .analysis_depth import ablation_report, depth_report
from .analysis_embeddings import embeddings_report
from .analysis_explanations import explanations_report
from .experiment import ARCHITECTURES, write_table
from .graph_store import GraphStore
from .inference import GraphPredictor, restore_model


class AnalysisInputs:
    def __init__(self, root):
        self.source = ExperimentSource(root)
        self.store = GraphStore.load(self.source.processed / "graphs.npz")

    @staticmethod
    def check_predictions(path, ids, actual, predictions=None):
        metadata = json.loads(path.with_name("metadata.json").read_bytes())
        with verified_file(path, metadata["output_sha256"][path.name]) as stream:
            rows = pd.read_csv(stream, converters={"y_true": float, "y_pred": float}).set_index("row_id").sort_index()
        expected = pd.Series(actual, index=ids).sort_index()
        if (not rows.index.is_unique or not rows.index.equals(expected.index)
                or not np.allclose(rows.y_true, expected, rtol=0, atol=1e-12)
                or not np.isfinite(rows.y_pred).all()):
            raise ValueError(f"Состав выборки или метки расходятся с файлом {path}")
        if predictions is not None:
            current = pd.Series(predictions, index=ids).sort_index()
            if not np.allclose(rows.y_pred, current, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Предсказания восстановленной модели расходятся с {path}")
        rows["y_true"] = expected
        rows["absolute_error"] = (expected - rows.y_pred).abs()
        return rows


def final_folders(run, cv):
    pure = cv[cv.variant.eq("full") & cv.architecture.isin(ARCHITECTURES)]
    counts = pure.groupby(["architecture", "depth"]).fold.apply(lambda x: set(x) == {0, 1, 2} and len(x) == 3)
    if len(counts) != 8 or not counts.all():
        raise ValueError("Требуются три фолда двух глубин четырёх GNN")
    depth_scores = pure.groupby(["architecture", "depth"]).mae.mean().reset_index()
    selected = depth_scores.sort_values(["mae", "depth", "architecture"]).drop_duplicates("architecture")
    champion = selected.iloc[0]
    depths = {**dict(zip(selected.architecture, selected.depth, strict=True)),
              "atom_pooling": 3, "hybrid": int(champion.depth)}
    folders = {name: run / name / f"depth_{depth}" / "final" for name, depth in depths.items()}
    for name, folder in folders.items():
        if not (folder / "metadata.json").is_file():
            raise FileNotFoundError(f"Отсутствует результат финального обучения {name} в {folder}")
    return folders, champion.architecture


def measure_models(root, inputs, folders):
    val = inputs.source.validation("descriptors")
    _, y_train, train_ids = inputs.source.training_arrays("descriptors")
    positions = np.argsort(val.row_ids)[:100]
    smiles = val.smiles[positions]
    groups = inputs.source.rows["validation"].structural_group_id
    rows = []
    for name, folder in folders.items():
        restored = GraphPredictor.load(folder)
        info = json.loads((folder / "metrics.json").read_bytes())
        valid = inputs.check_predictions(folder / "validation_predictions.csv", val.row_ids, val.y)
        oof = inputs.check_predictions(folder / "oof_predictions.csv", train_ids, y_train)
        if (not groups.equals(valid.structural_group_id) or not np.array_equal(
                oof.structural_group_id, inputs.source.rows["train"].structural_group_id.loc[oof.index])):
            raise ValueError("Нарушена привязка групп к прогнозам")
        for fold, (_, held) in enumerate(inputs.source.folds):
            if not np.array_equal(oof.index[oof.fold == fold], train_ids[held]):
                raise ValueError("Сохранённые OOF-прогнозы расходятся с фолдом Train")
        train_abs = oof.absolute_error.groupby(oof.fold).mean()
        metrics = calculate_metrics(valid.y_true, valid.y_pred)
        prepared = restored.prepare(smiles)
        if not np.allclose(restored.predict(prepared), valid.loc[val.row_ids[positions], "y_pred"], rtol=1e-5, atol=1e-5):
            raise ValueError("Полный прогноз по SMILES отличается от прогноза по архиву графов")
        latency = benchmark_inference(restored, prepared)
        full = benchmark_inference(restored, smiles, transform=restored.prepare)
        weight = folder / "model.pt"
        files = [weight, folder / "model_config.json", folder / "graph_feature_schema.json"]
        if name == "hybrid":
            files.append(folder / "scaler.joblib")
        artifact = weight.relative_to(root) if weight.is_relative_to(root) else weight
        rows.append({
            "model_id": f"stage13:{name}:depth_{info['depth']}", "model_name": name, "model_family": "gnn",
            "feature_set": "graph_descriptors" if name == "hybrid" else "graph",
            "origin": "stage13", "depth": info["depth"], "cv_mae": train_abs.mean(),
            "oof_mae": oof.absolute_error.mean(), "validation_mae": metrics["mae"],
            "validation_rmse": metrics["rmse"], "validation_r2": metrics["r2"],
            "validation_median_ae": metrics["median_absolute_error"], "validation_bias": metrics["mean_bias"],
            "group_macro_mae": valid.absolute_error.groupby(groups).mean().mean(), "parameters": info["parameters"],
            "fit_time_seconds": info["train_seconds"], "inference_p95_ms": latency["single_p95_ms"],
            "smiles_inference_p95_ms": full["single_p95_ms"], "inference_batch_p95_ms": latency["batch_p95_ms"],
            "smiles_batch_p95_ms": full["batch_p95_ms"], "weights_size_bytes": weight.stat().st_size,
            "model_size_bytes": sum(file.stat().st_size for file in files),
            "artifact_path": str(artifact),
        })
    return pd.DataFrame(rows).sort_values(["validation_mae", "model_id"]).reset_index(drop=True)


def comparison_tables(board, ranking_path):
    previous = pd.read_csv(ranking_path)
    eligible = previous.loc[previous.selection_eligible]
    if eligible.model_id.duplicated().any() or board.model_id.duplicated().any():
        raise ValueError("Идентификаторы моделей должны быть уникальны")
    fields = ["model_id", "model_name", "feature_set", "origin", "cv_mae", "oof_mae", "validation_mae",
              "validation_rmse", "validation_r2", "group_macro_mae", "inference_p95_ms",
              "smiles_inference_p95_ms", "model_size_bytes", "artifact_path"]
    previous_groups = {"classical": ~eligible.model_family.isin(["mlp", "ensemble"]),
                       "mlp": eligible.model_family.eq("mlp")}
    return {
        family: pd.concat([eligible.loc[mask, fields], board[fields]]).sort_values(["validation_mae", "model_id"])
        for family, mask in previous_groups.items()
    }


def write_conclusions(output, board, comparisons, depth, geometry, ablation, best):
    pure = board.loc[board.model_name.eq(best)].iloc[0]
    strongest = board.iloc[0]
    control = board.loc[board.model_name.eq("atom_pooling")].iloc[0]
    hybrid = board.loc[board.model_name.eq("hybrid")].iloc[0]
    lines = [
        "# Графовые модели водной растворимости", "",
        f"По средней MAE трёх структурных фолдов среди четырёх чистых GNN выбран {best}, "
        f"глубина {int(pure.depth)}, CV MAE {pure.cv_mae:.4f} LogS. На Validation эта сеть получила "
        f"{pure.validation_mae:.4f} LogS. Минимальная MAE среди шести финальных графовых конфигураций "
        f"у {strongest.model_name} ({strongest.validation_mae:.4f} LogS).", "",
        f"У контроля AtomPooling MAE составила {control.validation_mae:.4f}, у гибрида {hybrid.validation_mae:.4f} LogS. "
        f"Разности MAE относительно выбранной чистой GNN равны {control.validation_mae - pure.validation_mae:+.4f} "
        f"и {hybrid.validation_mae - pure.validation_mae:+.4f} LogS соответственно.", "",
    ]
    for family, table in comparisons.items():
        ref = table.loc[table.origin.ne("stage13")].iloc[0]
        lines.append(f"Лучший результат среди {'MLP' if family == 'mlp' else 'классических моделей'} на той же "
                     f"Validation показала {ref.model_id} с MAE {ref.validation_mae:.4f}. "
                     f"Разность для {best} равна {pure.validation_mae - ref.validation_mae:+.4f} LogS.")
    lines += ["", "## Глубина и сходство атомов", "",
              "| GNN | Δ CV MAE, 5 − 3 слоя | Сходство после слоя 1 → 5 в глубокой модели |",
              "| --- | ---: | ---: |"]
    for name, rows in depth.groupby("architecture"):
        scores = rows.set_index("depth").mean_cv_mae
        similarity = geometry.loc[geometry.architecture.eq(name) & geometry.depth.eq(5)].groupby("layer").mean_neighbor_cosine.mean()
        lines.append(f"| {name} | {scores[5] - scores[3]:+.4f} | {similarity[1]:.3f} → {similarity[5]:.3f} |")
    lines += ["", "Каждая модель измерена на своей отложенной части Train. Косинус считается по уникальным "
              "химическим связям с ненулевыми нормами, затем усредняется по молекулам с такими связями. "
              "Для дистанции используются все пары атомов внутри молекулы, дисперсия усреднена по координатам. "
              "В таблице отражены нормы градиента средней Huber loss фолда по параметрам и выходным состояниям слоя. "
              "У MPNN параметры перехода общие, градиент выходных состояний измерен для каждого шага. "
              "Рост косинусного сходства следует интерпретировать совместно с изменением ошибки.", "",
              "## Абляции", "", "| Изменение | Средняя CV MAE | Δ к полному графу | Параметры |",
              "| --- | ---: | ---: | ---: |"]
    labels = {"full": "Полный граф", "no_edges": "Нулевые признаки связей", "no_stereo": "Нулевая стереохимия",
              "mean_only": "Mean pooling", "sum_only": "Sum pooling", "no_residual": "Без остаточной связи",
              "graph_descriptors": "Граф и дескрипторы"}
    for key, group in ablation.groupby("variant"):
        lines.append(f"| {labels[key]} | {group.mae.mean():.4f} | {group.delta_mae.mean():+.4f} | "
                     f"{int(group.parameters.iloc[0])} |")
    lines += ["", "Положительная разность означает рост ошибки. При выборе одного pooling уменьшается ширина "
              "регрессионной головы и число параметров. Дисперсия по трём фолдам отражает различия между "
              "структурными семействами и объёмом их представления в Train.", "",
              "Задержка измерена на CPU по первым 100 row_id Validation. Использованы 10 прогревочных вызовов, "
              "100 одиночных прогнозов и 20 пакетных. Полный путь включает разбор SMILES, построение графа, "
              "расчёт и преобразование дескрипторов для гибрида. Размер модели включает веса, конфигурацию, схему "
              "графа и scaler для гибрида. Веса, молекулы и параметры среды определяют "
              "применимость измеренной задержки.", "",
              "Все сравнения выше относятся к development-выборке. Двумерный граф описывает заданную форму "
              "соединения. Влияние pH, температуры, кристаллической формы и условий измерения по такому "
              "входу выделить нельзя. Независимая внешняя валидация потребует другого источника измерений.", ""]
    (output / "conclusions.md").write_text("\n".join(lines), encoding="utf-8")


def run_analysis(root, run_dir, report_dir, mode="full"):
    root, run, reports = map(Path, (root, run_dir, report_dir))
    if mode not in {"full", "leaderboard", "embeddings", "explain", "ablation"}:
        raise ValueError(f"Неизвестный вид анализа графовых моделей: {mode}")
    reports.mkdir(parents=True, exist_ok=True)
    cv = pd.read_csv(run / "cv_results.csv")
    if mode == "ablation":
        result = ablation_report(cv)
        write_table(result, reports / "ablation_results.csv")
        return result
    folders, best = final_folders(run, cv)
    inputs = AnalysisInputs(root)
    config = json.loads((run / "experiment.json").read_bytes())["config"]
    torch.set_num_threads(config["cpu_threads"])
    if mode in {"embeddings", "full"}:
        embeddings_report(restore_model(folders[best]), folders[best], inputs, reports)
    if mode in {"explain", "full"}:
        explanations_report(restore_model(folders[best]), folders[best], inputs, reports)
    if mode in {"embeddings", "explain"}:
        return
    board = measure_models(root, inputs, folders)
    comparisons = comparison_tables(board, root / "reports/optimization/final_leaderboard.csv")
    with TemporaryDirectory(dir=reports) as temp:
        draft = Path(temp) / "report"
        draft.mkdir()
        board.to_csv(draft / "leaderboard.csv", index=False)
        cv.loc[cv.variant.eq("full")].to_csv(draft / "cv_results.csv", index=False)
        for group, comparison in comparisons.items():
            comparison.to_csv(draft / f"comparison_with_{group}.csv", index=False)
        if mode == "full":
            (draft / "figures").mkdir()
            ablation = ablation_report(cv)
            ablation.to_csv(draft / "ablation_results.csv", index=False)
            depth, geometry = depth_report(cv, inputs, run, draft, restore_model)
            write_conclusions(draft, board, comparisons, depth, geometry, ablation, best)
        publish_report_files(draft, reports)
    return board
