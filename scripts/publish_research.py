import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DESTINATION = ROOT / "public" / "research"
NAMES = {
    "stage10:dummy_median:dummy": "Train median",
    "stage10:esol_refit:esol": "ESOL refit",
    "stage10:xgboost:combined": "XGBoost baseline",
    "stage11:mlp_large:descriptors": "Descriptor MLP",
    "stage12:xgboost:combined": "Tuned XGBoost",
    "stage12:ensemble_weighted:mixed": "Weighted ensemble",
    "stage13:gcn:depth_5": "GCN (5 layers)",
    "stage13:hybrid:depth_5": "GCN + descriptors",
}


def table(path):
    return pd.read_csv(REPORTS / path)


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=12))


def publish(name, data):
    DESTINATION.mkdir(exist_ok=True, parents=True)
    (DESTINATION / f"{name}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def benchmarks():
    protocol = json.loads((ROOT / "configs/final_evaluation.json").read_text())
    primary = protocol["primary_model"]
    candidates = {c["id"]: c for c in protocol["candidate_artifacts"]}
    intervals = (
        table("final/bootstrap_intervals.csv")
        .query('metric == "mae"')
        .set_index("model_id")
    )
    models = []
    for row in table("final/test_leaderboard.csv").itertuples():
        candidate = candidates[row.model_id]
        interval = intervals.loc[row.model_id]
        models.append(
            {
                "model_id": row.model_id.replace(":", "-").replace("_", "-"),
                "name": NAMES[row.model_id],
                "representation": candidate.get("feature_set")
                or (
                    "graph+descriptors"
                    if "hybrid" in row.model_id.split(":")
                    else "graph"
                ),
                "cv_mae": candidate["cv_mae"],
                "validation_mae": row.validation_mae,
                "test_mae": row.mae,
                "smiles_p95_ms": candidate.get("performance", {}).get("smiles_inference_p95_ms"),
                "test_rmse": row.rmse,
                "test_r2": row.r2,
                "interval_low": interval.ci_lower,
                "interval_high": interval.ci_upper,
            }
        )
    calibration = (
        table("final/interval_coverage.csv")
        .query(
            'model_id == @primary and method == "similarity" and similarity_bin == "all"'
        )
        .iloc[0]
    )
    similarity = table("final/error_analysis.csv").query(
        'dimension == "similarity" and model_id == @primary'
    )
    parity = table("final/test_predictions.csv").query("model_id == @primary")
    epochs = pd.read_csv(
        ROOT
        / "artifacts/gnn/v1.0-cpu-seed42/gcn/depth_5/cv/fold_0/training_history.csv"
    )
    ablations = (
        table("gnn/ablation_results.csv")
        .groupby("variant", as_index=False)[["mae", "delta_mae"]]
        .mean()
    )
    with np.load(
        REPORTS / "gnn/embeddings/validation_embeddings.npz", allow_pickle=False
    ) as archive:
        coords = archive["gnn_pca"]
        embedding = pd.DataFrame(
            {"pc1": coords[:, 0], "pc2": coords[:, 1], "log_s": archive["LogS"]}
        )
    return {
        "property_id": "aqueous_solubility",
        "unit": "LogS",
        "models": models,
        "primary_model": primary.replace(":", "-").replace("_", "-"),
        "calibration": {
            "nominal": calibration.target_coverage,
            "observed": calibration.coverage_probability,
            "width": calibration.mean_prediction_interval_width,
            "count": int(calibration["count"]),
        },
        "similarity": records(similarity[["category", "count", "mae"]]),
        "ablations": records(ablations),
        "learning_curves": records(
            epochs[["epoch", "train_online_mae", "validation_mae"]]
        ),
        "parity": records(parity[["y_true", "y_pred"]]),
        "embedding": records(embedding),
        "pairs": records(
            table("final/paired_comparisons.csv")[
                ["model_a", "model_b", "delta_mae", "ci_lower", "ci_upper"]
            ]
        ),
        "importance": records(
            table("optimization/explainability/shap_importance.csv").nlargest(
                20, "mean_abs_shap"
            )
        ),
    }


def datasets():
    counts = json.loads((REPORTS / "cleaning/summary.json").read_text())
    split = (
        table("split/split_statistics.csv")
        .query('method == "hybrid_scaffold"')
        .set_index("split")
        .rows
    )
    return {
        "datasets": [
            {
                "id": "aqsoldb",
                "name": "AqSolDB",
                "version": "1.0",
                "license": "CC0-1.0",
                "source_url": "https://doi.org/10.7910/DVN/OVHAW8",
                "raw_rows": counts["input_rows"],
                "retained_rows": counts["kept_rows"],
                "train": int(split.train),
                "validation": int(split.validation),
                "test": int(split.test),
                "split": "Hybrid scaffold v1.1",
                "limitations": [
                    "Nine sources combine measurements under different pH and temperature conditions.",
                    "Crystal form and experimental conditions are unavailable for many compounds.",
                    "Two invalid structures were excluded. The split preserves salts and charged forms.",
                    "Evaluation uses a held-out subset of AqSolDB. External validation remains open.",
                ],
            }
        ]
    }


if __name__ == "__main__":
    publish("benchmarks", benchmarks())
    publish("datasets", datasets())
