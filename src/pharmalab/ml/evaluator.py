from time import perf_counter

import numpy as np
import pandas as pd

from .metrics import calculate_metrics


def calculate_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    actual = np.asarray(y_true, dtype=np.float64)
    predicted = np.asarray(y_pred, dtype=np.float64)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Для остатков нужны непустые векторы одинаковой длины")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Целевые значения и прогнозы должны быть конечными")
    return actual - predicted


def prediction_table(row_ids, y_true, y_pred) -> pd.DataFrame:
    residuals = calculate_residuals(y_true, y_pred)
    ids = np.asarray(row_ids)
    if (ids.shape != residuals.shape or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0) or not pd.Index(ids).is_unique):
        raise ValueError("Каждому прогнозу должен соответствовать уникальный целый row_id")
    return pd.DataFrame({"row_id": ids, "actual_logs": y_true, "predicted_logs": y_pred,
                         "residual": residuals, "absolute_error": np.abs(residuals)})


def evaluate_model(model, X: np.ndarray, y: np.ndarray, row_ids: np.ndarray) -> dict:
    predictions = model.predict(X)
    return {"metrics": calculate_metrics(y, predictions), "predictions": prediction_table(row_ids, y, predictions)}


def benchmark_inference(model, X: np.ndarray, *, transform=None) -> dict:
    if not len(X):
        raise ValueError("Для измерения задержки нужны объекты валидационной выборки")
    batch = X[:100]

    def predict(values):
        return model.predict(values if transform is None else transform(values))

    for i in range(10):
        pos = i % len(batch)
        predict(batch[pos:pos + 1])
    single = np.empty(100)
    for i in range(len(single)):
        pos = i % len(batch)
        start = perf_counter()
        predict(batch[pos:pos + 1])
        single[i] = (perf_counter() - start) * 1000
    batches = np.empty(20)
    for i in range(len(batches)):
        start = perf_counter()
        predict(batch)
        batches[i] = (perf_counter() - start) * 1000
    return {"single_median_ms": float(np.median(single)), "single_p95_ms": float(np.quantile(single, 0.95)),
            "batch_size": len(batch), "batch_median_ms": float(np.median(batches)),
            "batch_p95_ms": float(np.quantile(batches, 0.95))}
