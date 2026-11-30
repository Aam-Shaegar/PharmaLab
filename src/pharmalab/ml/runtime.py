import sys

from joblib.externals.loky import ProcessPoolExecutor
from joblib.externals.loky.backend import get_context


def call_with_model_runtime(backend, function, *args):
    openmp_boosters = {"xgboost", "lightgbm"}
    if sys.platform == "darwin":
        if backend == "torch":
            isolate = any(name in sys.modules for name in openmp_boosters)
        else:
            isolate = (backend is None or backend in openmp_boosters) and "torch" in sys.modules
        if isolate:
            with ProcessPoolExecutor(max_workers=1, context=get_context("loky")) as worker:
                return worker.submit(function, *args).result()
    return function(*args)
