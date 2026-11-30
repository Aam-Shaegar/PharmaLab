import numpy as np


def _errors(y_true, y_pred):
    actual, predicted = (np.asarray(v) for v in (y_true, y_pred))
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Нужны два непустых одномерных массива одной длины")
    if any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in (actual, predicted)):
        raise ValueError("Ожидаются конечные действительные числа")
    actual = actual.astype(np.float64, copy=False)
    return actual, predicted.astype(np.float64, copy=False) - actual


def _r2(actual, errors):
    if len(actual) < 2 or np.all(actual == actual[0]):
        return None
    centered = actual - actual.mean()
    return float(1 - np.dot(errors, errors) / np.dot(centered, centered))


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    actual, errors = _errors(y_true, y_pred)
    absolute = np.abs(errors)
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "r2": _r2(actual, errors),
        "median_absolute_error": float(np.median(absolute)),
        "mean_bias": float(errors.mean()),
    }


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(_errors(y_true, y_pred)[1])))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(_errors(y_true, y_pred)[1]))))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    return _r2(*_errors(y_true, y_pred))


def median_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.median(np.abs(_errors(y_true, y_pred)[1])))


def mean_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(_errors(y_true, y_pred)[1]))
