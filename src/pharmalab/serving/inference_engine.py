import math

import numpy as np

from . import metrics
from .chemistry import Molecule
from .contracts import MAX_BATCH, MAX_NEIGHBORS, PROPERTY, TARGET
from .errors import InvalidInput, UnknownModel, UnsupportedOperation
from .uncertainty import estimate_interval


def prepare(value):
    with metrics.FEATURE_TIME.time():
        molecule = Molecule(value)
        try:
            descriptors = molecule.descriptors
        except (ValueError, ArithmeticError, RuntimeError) as error:
            raise InvalidInput(
                "Расчёт молекулярных признаков недоступен для этой структуры"
            ) from error
        for name, histogram in metrics.FEATURES.items():
            histogram.observe(descriptors[name])
        metrics.FRAGMENTS.observe(molecule.fragments)
        return molecule


class InferenceEngine:
    def __init__(self, registry):
        self.registry = registry

    def resolve(self, property_id, model_id, version):
        if property_id and property_id != PROPERTY:
            raise UnknownModel("Свойство недоступно")
        return self.registry.get_model(model_id, version)

    def predict_many(
        self,
        molecules,
        model,
        include_uncertainty=False,
        include_similarity=False,
        request_id="",
    ):
        if not 1 <= len(molecules) <= MAX_BATCH:
            raise InvalidInput("Допустимый размер батча от 1 до 32")
        data = model.manifest
        with metrics.INFERENCE_TIME.labels(data["model_id"]).time():
            values = np.asarray(model.predictor.predict(molecules), dtype=np.float64)
        if values.shape != (len(molecules),) or not np.isfinite(values).all():
            raise ValueError("Модель вернула некорректный результат")
        result = []
        for molecule, value in zip(molecules, values, strict=True):
            value = float(value)
            warnings = []
            row = {
                "request_id": request_id,
                "canonical_smiles": molecule.canonical,
                "property_id": PROPERTY,
                "model": {
                    "model_id": data["model_id"],
                    "version": data["model_version"],
                },
                "prediction": value,
                "target": TARGET,
                "descriptors": molecule.descriptors,
                "feature_schema_version": data["feature_schema_version"],
                "warnings": warnings,
            }
            try:
                concentration = math.pow(10, value)
                if math.isfinite(concentration) and concentration > 0:
                    row["solubility_mol_l"] = concentration
                else:
                    warnings.append("SOLUBILITY_CONVERSION_OUT_OF_RANGE")
            except OverflowError:
                warnings.append("SOLUBILITY_CONVERSION_OUT_OF_RANGE")
            if include_uncertainty or include_similarity:
                _, domain = model.reference.query(molecule)
                metrics.SIMILARITY.observe(domain["max_similarity"])
                if include_similarity:
                    row["applicability"] = domain
                if domain["max_similarity"] < 0.3:
                    warnings.append("LOW_STRUCTURAL_SIMILARITY")
                if include_uncertainty:
                    if model.calibration is None:
                        warnings.append("PREDICTION_INTERVAL_UNAVAILABLE")
                    else:
                        row["interval"] = estimate_interval(
                            value, domain["max_similarity"], model.calibration
                        )
            metrics.OUTPUT.labels(data["model_id"]).observe(value)
            result.append(row)
        metrics.PREDICTIONS.labels(data["model_id"]).inc(len(molecules))
        return result

    def predict(self, smiles, property_id="", model_id="", version="", **options):
        model = self.resolve(property_id, model_id, version)
        return self.predict_many([prepare(smiles)], model, **options)[0]

    def similar(self, smiles, model, limit):
        if not 1 <= limit <= MAX_NEIGHBORS:
            raise InvalidInput("Допустимо от 1 до 20 аналогов")
        neighbors, domain = model.reference.query(prepare(smiles), limit)
        metrics.SIMILARITY.observe(domain["max_similarity"])
        return {"neighbors": neighbors, "applicability": domain}

    def explain(self, smiles, model):
        if not model.manifest["capabilities"]["explainability"]:
            raise UnsupportedOperation("Для данной версии объяснения недоступны")
        return model.predictor.explain(prepare(smiles))
