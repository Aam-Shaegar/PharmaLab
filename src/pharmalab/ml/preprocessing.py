from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ..features import FEATURE_NAMES
from .model_registry import experiment_matrix


_SCALED = {"linear_regression", "ridge", "lasso", "elastic_net", "knn", "svr"}
_SPARSE = {"ridge", "lasso", "elastic_net", "svr"}


def build_preprocessor(model_name: str, feature_set: str):
    if (model_name, feature_set) not in experiment_matrix():
        raise ValueError(f"Неподдерживаемая пара модели и признаков: {model_name}, {feature_set}")
    if model_name not in _SCALED or feature_set == "morgan":
        return "passthrough"
    if feature_set == "descriptors":
        return StandardScaler()
    return ColumnTransformer([("descriptors", StandardScaler(), slice(0, len(FEATURE_NAMES)))],
                             remainder="passthrough")


def build_model_pipeline(estimator, model_name: str, feature_set: str) -> Pipeline:
    steps = [("preprocessor", build_preprocessor(model_name, feature_set))]
    if model_name in _SPARSE and feature_set in ("morgan", "combined"):
        steps.append(("sparse", FunctionTransformer(csr_matrix)))
    return Pipeline([*steps, ("model", estimator)])
