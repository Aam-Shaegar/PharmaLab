import math

from ..optimization.uncertainty import predict_interval


def estimate_interval(value, maximum_similarity, calibration):
    lower, upper = predict_interval(value, maximum_similarity, calibration)
    coverage = calibration["coverage"]
    if not math.isfinite(lower) or not math.isfinite(upper) or not 0 < coverage < 1:
        raise ValueError("Некорректный результат калибровки интервала")
    return {
        "lower": lower,
        "upper": upper,
        "nominal_coverage": coverage,
        "method": "empirical_oof_residuals",
        "guaranteed_coverage": False,
    }
