import json
from importlib import import_module

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from ..schema import PROJECT_ROOT
from .models.esol import ESOLFixedRegressor
from .models.tanimoto_knn import TanimotoKNNRegressor


FEATURE_SETS = ("descriptors", "morgan", "combined")
_SPECIAL_FEATURES = {
    "dummy_mean": "dummy",
    "dummy_median": "dummy",
    "esol_fixed_rdkit_approx": "esol",
    "esol_refit": "esol",
    "tanimoto_knn": "morgan",
}
_ESTIMATORS = {
    "dummy_mean": DummyRegressor,
    "dummy_median": DummyRegressor,
    "esol_fixed_rdkit_approx": ESOLFixedRegressor,
    "esol_refit": LinearRegression,
    "linear_regression": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
    "elastic_net": ElasticNet,
    "knn": KNeighborsRegressor,
    "tanimoto_knn": TanimotoKNNRegressor,
    "svr": SVR,
    "random_forest": RandomForestRegressor,
    "extra_trees": ExtraTreesRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}
_EXTERNAL_ESTIMATORS = {
    "xgboost": ("xgboost", "XGBRegressor"),
    "catboost": ("catboost", "CatBoostRegressor"),
    "lightgbm": ("lightgbm", "LGBMRegressor"),
}


def list_available_models() -> list[str]:
    return [*_ESTIMATORS, *_EXTERNAL_ESTIMATORS]


def experiment_matrix() -> list[tuple[str, str]]:
    return [(name, features) for name in list_available_models()
            for features in ((_SPECIAL_FEATURES[name],) if name in _SPECIAL_FEATURES else FEATURE_SETS)]


def _configuration(model_name: str, config: dict | None) -> tuple[dict, dict]:
    if model_name not in _ESTIMATORS and model_name not in _EXTERNAL_ESTIMATORS:
        raise ValueError(f"Неизвестная модель: {model_name}")
    if config is None:
        config = json.loads((PROJECT_ROOT / "configs" / "classical_models.json").read_bytes())
    try:
        model = config["models"][model_name]
        params, grid = model["params"], model["grid"]
    except KeyError as exc:
        raise ValueError(f"Отсутствует конфигурация модели {model_name}") from exc
    if not isinstance(params, dict) or not isinstance(grid, dict):
        raise ValueError(f"params и grid модели {model_name} должны быть словарями")
    if set(params) & set(grid) or any(not isinstance(choices, list) or not choices for choices in grid.values()):
        raise ValueError(f"Некорректная сетка параметров модели {model_name}")
    return dict(params), {key: list(options) for key, options in grid.items()}


def get_parameter_grid(model_name: str, *, config: dict | None = None) -> dict:
    _, grid = _configuration(model_name, config)
    return grid


def get_model(model_name: str, params: dict, seed: int = 42, *, config: dict | None = None):
    fixed, grid = _configuration(model_name, config)
    options = {**fixed, **{key: values[0] for key, values in grid.items()}, **params}
    for key in ("random_state", "random_seed"):
        if key in fixed:
            options[key] = seed
    for key in ("n_jobs", "thread_count"):
        if key in fixed and config is not None:
            options[key] = config["model_threads"]
    if model_name in _EXTERNAL_ESTIMATORS:
        module, name = _EXTERNAL_ESTIMATORS[model_name]
        return getattr(import_module(module), name)(**options)
    return _ESTIMATORS[model_name](**options)
