from typing import Protocol

import numpy as np

from .chemistry import Molecule


class MolecularPredictor(Protocol):
    def predict(self, smiles: list[str]) -> list[float]: ...


class PreparedPredictor(Protocol):
    def predict(self, molecules: list[Molecule]) -> np.ndarray: ...
