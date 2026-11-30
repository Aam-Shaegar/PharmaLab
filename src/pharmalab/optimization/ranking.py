import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from ..report_files import publish_report_files
from .candidates import load_previous_results


COST = "smiles_inference_p95_ms"
OBJECTIVES = ["validation_mae", COST, "model_size_bytes"]


def rank_models(frame: pd.DataFrame) -> pd.DataFrame:
    rows = frame.copy()
    if not rows.model_id.is_unique:
        raise ValueError("В рейтинге повторяется идентификатор модели")
    eligible = rows.status.eq("success") & rows.model_name.ne("esol_fixed_rdkit_approx")
    if not np.isfinite(rows.loc[eligible, OBJECTIVES + ["validation_rmse", "cv_mae"]]).all(axis=None):
        raise ValueError("Для ранжирования нужны измеренные ошибки и затраты")
    if (rows.loc[eligible, OBJECTIVES] < 0).any(axis=None):
        raise ValueError("Затраты и абсолютная ошибка должны быть неотрицательными")
    rows["selection_eligible"] = eligible
    rows = rows.sort_values(["selection_eligible", "validation_mae", "validation_rmse", "cv_mae", "model_id"],
                            ascending=[False, True, True, True, True]).reset_index(drop=True)
    rows["rank"] = pd.Series(range(1, len(rows) + 1), dtype="Int64").where(rows.selection_eligible)
    rows["pareto_optimal"] = False
    candidates = rows.loc[rows.selection_eligible, OBJECTIVES].to_numpy()
    for i, point in enumerate(candidates):
        dominated = (np.all(candidates <= point, axis=1) & np.any(candidates < point, axis=1)).any()
        rows.loc[i, "pareto_optimal"] = not dominated
    return rows


def shortlist(ranked: pd.DataFrame, tolerance: float = .05) -> pd.DataFrame:
    eligible = ranked.loc[ranked.selection_eligible].sort_values("rank")
    singles = eligible.loc[eligible.model_family.ne("ensemble")]
    if singles.empty:
        raise ValueError("Нет одиночных кандидатов для shortlist")
    classical = singles.loc[~singles.model_family.isin(["mlp", "baseline"])]
    nets = singles.loc[singles.model_family.eq("mlp")]
    ensembles = eligible.loc[eligible.model_family.eq("ensemble") & eligible.validation_mae.lt(singles.iloc[0].validation_mae)]
    light = singles.loc[singles.validation_mae.le(singles.iloc[0].validation_mae + tolerance)].sort_values(
        [COST, "model_size_bytes", "model_id"])
    roles = [("best_classical", classical), ("best_mlp", nets), ("best_ensemble", ensembles), ("lightweight", light)]
    return pd.DataFrame([dict(rows.iloc[0], role=name) for name, rows in roles if not rows.empty]).reset_index(drop=True)


def write_report(config, artifacts: Path, reports: Path):
    previous = load_previous_results()
    previous["optimization_method"] = np.where(previous.origin == "stage10", "grid_search", "mlp_cv")
    previous.loc[previous.model_family == "baseline", "optimization_method"] = "baseline"
    selected = pd.read_csv(reports / "selected_candidates.csv")
    rows = []
    for record in selected.itertuples():
        directory = artifacts / record.model_name
        metrics = json.loads((directory / "metrics.json").read_bytes())
        decision = json.loads((directory / "best_params.json").read_bytes())
        rows.append(dict(metrics, model_family=record.model_family, optimization_method="tpe",
                         retained_source=decision["source"]))
    for strategy in ("uniform", "weighted"):
        metrics = json.loads((artifacts / "ensemble" / strategy / "metrics.json").read_bytes())
        rows.append(dict(metrics, model_family="ensemble", optimization_method=strategy))
    new = pd.DataFrame(rows)
    new["origin"] = "stage12"
    new["model_id"] = new.origin + ":" + new.model_name + ":" + new.feature_set
    new["status"] = "success"
    all_rows = pd.concat([previous, new], ignore_index=True).rename(columns={"cv_mae_mean": "cv_mae"})
    intervals = pd.read_csv(reports / "statistics/bootstrap_intervals.csv")
    if set(intervals.model_id) != set(all_rows.loc[all_rows.status.eq("success"), "model_id"]):
        raise ValueError("Множество моделей с bootstrap-интервалами расходится с рейтингом")
    stats = intervals[["model_id", "mae", "group_macro_mae", "ci_lower", "ci_upper"]].rename(
        columns={"ci_lower": "bootstrap_ci_lower", "ci_upper": "bootstrap_ci_upper"})
    all_rows = all_rows.merge(stats, how="left", on="model_id", validate="one_to_one")
    success = all_rows.status.eq("success")
    if not np.allclose(all_rows.loc[success, "validation_mae"], all_rows.loc[success, "mae"], rtol=0, atol=1e-8):
        raise ValueError("MAE в отчёте bootstrap расходится с исходными прогнозами")
    seeds = pd.read_csv(reports / "seed_robustness.csv")
    expected_seeds = {(r.model_name, r.feature_set, seed) for r in selected.itertuples()
                      for seed in config["robustness_seeds"]}
    keys = ["model_name", "feature_set", "seed"]
    if (seeds.duplicated(keys).any() or set(seeds[keys].itertuples(index=False, name=None)) != expected_seeds
            or not np.isfinite(seeds.validation_mae).all()):
        raise ValueError("В отчёте по seed отсутствуют обязательные измерения")
    measured = seeds.groupby(["model_name", "feature_set"]).validation_mae.std(ddof=1)
    all_rows["seed_mae_std"] = [
        measured.get((r.model_name, r.feature_set), np.nan) if r.origin == "stage12" else np.nan
        for r in all_rows.itertuples()
    ]
    fields = ["model_id", "model_name", "model_family", "feature_set", "feature_count", "origin", "optimization_method",
              "retained_source", "status", "cv_mae", "oof_mae", "validation_mae", "validation_rmse",
              "validation_r2", "group_macro_mae", "bootstrap_ci_lower", "bootstrap_ci_upper", "seed_mae_std",
              "inference_p95_ms", COST, "model_size_bytes", "artifact_path"]
    ranked = rank_models(all_rows[fields])
    finalists = shortlist(ranked)
    rows = ["# Кандидаты PharmaLab для сравнения с GNN", "",
            f"В таблице {len(ranked)} конфигураций. Для выбора доступны {int(ranked.selection_eligible.sum())}. "
            "Ошибки измерены на одной development-выборке из 998 молекул. "
            "Интервалы рассчитаны по структурным группам. Test закрыт.", "",
            "| Роль | Модель | Признаки | MAE | 95% интервал MAE | P95 из SMILES, мс |",
            "| --- | --- | --- | ---: | ---: | ---: |"]
    roles = {"best_classical": "Классическая", "best_mlp": "MLP", "best_ensemble": "Ансамбль",
             "lightweight": "Быстрый прогноз"}
    for r in finalists.itertuples():
        rows.append(f"| {roles[r.role]} | {r.model_name} | {r.feature_set} | {r.validation_mae:.4f} | "
                    f"{r.bootstrap_ci_lower:.4f}–{r.bootstrap_ci_upper:.4f} | {r.smiles_inference_p95_ms:.3f} |")
    if "best_ensemble" not in set(finalists.role):
        rows += ["", "Лучший одиночный кандидат достиг меньшей или равной MAE по сравнению с обоими ансамблями."]
    rows += ["", "Для компактного кандидата допустима прибавка MAE до 0,05 LogS относительно лучшей одиночной "
              "модели. Среди подходящих конфигураций выбран минимальный P95 полного прогноза на CPU, затем размер "
              "артефакта. Метка Парето учитывает MAE, P95 полного прогноза и размер одновременно.",
              "", "Значения разброса по seed приведены для четырёх конфигураций, исследованных на этом этапе. "
              "Результаты отдельных семейств, устойчивость и ошибки сохранены в тематических таблицах."]
    with TemporaryDirectory(dir=reports) as temp:
        draft = Path(temp) / "report"
        draft.mkdir()
        ranked.to_csv(draft / "final_leaderboard.csv", index=False)
        ranked.loc[ranked.origin.eq("stage12")].to_csv(draft / "leaderboard.csv", index=False)
        finalists.to_csv(draft / "shortlist.csv", index=False)
        draw_pareto(ranked, draft / "pareto.png")
        (draft / "conclusions.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
        publish_report_files(draft, reports)
    return ranked


def draw_pareto(rows, path):
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    data = rows[rows.selection_eligible]
    for name, group in data.groupby("model_family"):
        ax.scatter(group[COST], group.validation_mae, label=name, s=23, alpha=.7)
    frontier = data[data.pareto_optimal]
    ax.scatter(frontier[COST], frontier.validation_mae, marker="o", facecolors="none", edgecolors="black",
               s=72, linewidths=.8, label="Парето по трём критериям")
    ax.set(xscale="log", xlabel="P95 полного прогноза по SMILES на CPU, мс", ylabel="MAE Validation, LogS")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150)
