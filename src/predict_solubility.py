import argparse
import json
from pathlib import Path

from pharmalab.ml.prediction import predict_solubility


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
