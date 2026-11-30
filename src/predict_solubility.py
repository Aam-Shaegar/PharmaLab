import argparse
import json
from pathlib import Path

import numpy as np

from pharmalab.ml.artifacts import load_model
from pharmalab.ml.development import features_from_smiles


def predict_solubility(artifact: Path, smiles: list[str]) -> np.ndarray:
    artifact = Path(artifact)
    directory = artifact if artifact.is_dir() else artifact.parent
    info = json.loads((directory / "metadata.json").read_bytes())
    model = load_model(artifact)
    x = features_from_smiles(smiles, info["feature_set"])
    if x.shape[1] != info["feature_count"]:
        raise ValueError("Ширина признаков расходится с манифестом модели")
    predictions = np.asarray(model.predict(x), dtype=np.float64)
    if predictions.shape != (len(x),) or not np.isfinite(predictions).all():
        raise ValueError("Модель вернула некорректный прогноз LogS")
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Спрогнозировать водную растворимость по SMILES")
    parser.add_argument("--artifact", type=Path, required=True, help="Каталог доверенной модели или её model.joblib")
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
