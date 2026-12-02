import numpy as np


class EnsemblePredictor:
    def __init__(self, members):
        self.members = members
        self.weights = np.array([weight for _, weight, _ in members], dtype=np.float64)
        if (
            not members
            or np.any(self.weights < 0)
            or not np.isfinite(self.weights).all()
            or not np.isclose(self.weights.sum(), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("Некорректные веса ансамбля")

    def member_predictions(self, molecules):
        return np.column_stack(
            [member.predict(molecules) for _, _, member in self.members]
        )

    def predict(self, molecules):
        return self.member_predictions(molecules) @ self.weights

    def explain(self, molecule):
        weighted = self.member_predictions([molecule])[0] * self.weights
        return {
            "method": "weighted_member_predictions",
            "contributions": [
                {"feature": name, "value": float(value)}
                for (name, _, _), value in zip(self.members, weighted, strict=True)
            ],
            "interpretation": "Вклады равны произведениям прогнозов участников на их веса. "
            "Их сумма даёт LogS ансамбля.",
        }
