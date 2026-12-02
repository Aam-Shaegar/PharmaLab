from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter(
    "ml_predictions", "Molecules with a successful prediction", ("model",)
)
ERRORS = Counter("ml_prediction_errors", "Failed inference operations", ("code",))
DURATION = Histogram(
    "ml_prediction_duration_seconds", "Wall time per RPC", ("operation",)
)
FEATURE_TIME = Histogram(
    "ml_feature_extraction_duration_seconds", "Molecular preparation time"
)
INFERENCE_TIME = Histogram(
    "ml_model_inference_duration_seconds", "Time in predictor", ("model",)
)
LOADED = Gauge("ml_loaded_models", "Number of verified models loaded")
ACTIVE = Gauge("ml_active_requests", "Concurrent molecular operations")
BATCH = Histogram(
    "ml_batch_size", "Molecules per predict batch", buckets=(1, 2, 4, 8, 16, 32)
)
SIMILARITY = Histogram(
    "ml_structural_similarity",
    "Nearest Train neighbor Tanimoto",
    buckets=(0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1),
)
FEATURES = {
    "MolWt": Histogram(
        "ml_molecular_weight",
        "Molecular weight in g/mol",
        buckets=(30, 75, 120, 190, 300, 450, 700, 1100),
    ),
    "MolLogP": Histogram(
        "ml_molecular_logp",
        "Wildman-Crippen LogP",
        buckets=(-5, -2, 0, 1, 2, 3, 5, 8, 15),
    ),
    "TPSA": Histogram(
        "ml_polar_surface_area",
        "Topological polar surface area in square angstrom",
        buckets=(0, 10, 25, 40, 60, 90, 120, 200, 400),
    ),
    "HeavyAtomCount": Histogram(
        "ml_heavy_atom_count",
        "Heavy atoms",
        buckets=(1, 4, 8, 12, 16, 24, 32, 64, 128, 512),
    ),
}
FRAGMENTS = Histogram(
    "ml_fragment_count",
    "Number of disconnected molecular components",
    buckets=(1, 2, 3, 4, 8, 16),
)

OUTPUT = Histogram(
    "ml_predicted_logs",
    "Predicted log10 molar solubility",
    ("model",),
    buckets=(-12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2),
)
TRAIN_QUANTILES = Gauge(
    "ml_train_feature_quantile",
    "Training distribution quantile",
    ("model", "feature", "quantile"),
)
TRAIN_SIMILARITY = Gauge(
    "ml_train_similarity_fraction",
    "Train OOF maximum similarity bin fraction",
    ("model", "category"),
)


def record_reference(model_id, profile, calibration):
    for name, values in profile["feature_quantiles"].items():
        for quantile, value in zip(profile["quantiles"], values, strict=True):
            TRAIN_QUANTILES.labels(model_id, name, str(quantile)).set(value)
    if calibration:
        for record in calibration["bins"]:
            TRAIN_SIMILARITY.labels(model_id, record["category"]).set(
                record["count"] / profile["rows"]
            )
