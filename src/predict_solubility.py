import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from pharmalab.ml.artifacts import load_model
from pharmalab.ml.development import features_from_smiles
from pharmalab.ml.runtime import call_with_model_runtime


def predict_solubility(artifact: Path, smiles: list[str]) -> np.ndarray:
    artifact = Path(artifact)
    directory = artifact if artifact.is_dir() else artifact.parent
    ensemble = directory / "ensemble_config.json"
    if artifact == ensemble or (artifact == directory and ensemble.is_file()):
        from pharmalab.optimization.ensemble import load_ensemble

        with load_ensemble(ensemble) as model:
            return model.predict(smiles)
    info = json.loads((directory / "metadata.json").read_bytes())
    backend = "torch" if "model.pt" in info.get("output_sha256", {}) else info.get("model_name")
    return call_with_model_runtime(backend, _predict, artifact, directory, info, smiles)


def _predict(artifact, directory, info, smiles):
    feature_set = info["feature_set"]
    if "model.pt" in info.get("output_sha256", {}):
        from pharmalab.dl.experiment import load_predictor

        if artifact != directory and artifact.name != "model.pt":
            raise ValueError("Для MLP укажите каталог итоговой модели или её model.pt")
        model = load_predictor(directory)
        if model.preprocessor.feature_set != feature_set:
            raise ValueError("Набор признаков расходится с сохранённой предобработкой")
        threads = info["cpu_threads"]
    else:
        model = load_model(artifact)
        params = model.get_params()
        threads = params.get("model__thread_count") or params.get("model__n_jobs") or 4
    x = features_from_smiles(smiles, feature_set)
    if x.shape[1] != info["feature_count"]:
        raise ValueError("Ширина признаков расходится с манифестом модели")
    with threadpool_limits(limits=threads):
        predictions = np.asarray(model.predict(x), dtype=np.float64)
    if predictions.shape != (len(x),) or not np.isfinite(predictions).all():
        raise ValueError("Модель вернула некорректный прогноз LogS")
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Спрогнозировать водную растворимость по SMILES")
    parser.add_argument("--artifact", type=Path, required=True,
                        help="Каталог доверенной модели, model.joblib, model.pt или ensemble_config.json")
    parser.add_argument("smiles", nargs="+")
    args = parser.parse_args()
    try:
        predictions = predict_solubility(args.artifact, args.smiles)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Ошибка прогноза: {exc}\n")
    for value, prediction in zip(args.smiles, predictions, strict=True):
        print(json.dumps({"smiles": value, "predicted_logs": float(prediction)}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
