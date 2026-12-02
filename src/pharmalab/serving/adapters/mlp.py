import numpy as np

from ...dl.experiment import load_predictor


class MLPPredictor:
    def __init__(self, folder, feature_set):
        self.model = load_predictor(folder)
        self.feature_set = feature_set
        if self.model.preprocessor.feature_set != feature_set:
            raise ValueError("Предобработка не соответствует схеме MLP")

    def predict(self, molecules):
        return self.model.predict(
            np.stack([m.features(self.feature_set) for m in molecules])
        )
