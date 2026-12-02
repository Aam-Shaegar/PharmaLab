from functools import cached_property

import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors

from ..features import calculate_descriptors
from ..fingerprints import calculate_fingerprint, combine_features
from ..ml.models.esol import _from_mol
from ..molecules import parse_smiles
from ..standardization import standardize_smiles
from .contracts import MAX_ATOMS, MAX_BYTES
from .errors import InvalidInput


class Molecule:
    def __init__(self, value):
        if not isinstance(value, str) or not value.isascii() or len(value) > MAX_BYTES:
            raise InvalidInput("SMILES должен содержать не более 4096 байт ASCII")
        try:
            self.canonical = standardize_smiles(value)
            self.mol = parse_smiles(self.canonical)
        except (ValueError, RuntimeError) as error:
            raise InvalidInput("Некорректная молекулярная структура SMILES") from error
        if self.mol.GetNumAtoms() > MAX_ATOMS:
            raise InvalidInput("В структуре больше 512 явно представленных атомов")

    @cached_property
    def descriptors(self):
        return calculate_descriptors(self.mol)

    @cached_property
    def vector(self):
        return np.fromiter(self.descriptors.values(), dtype=np.float64)

    @cached_property
    def fingerprint(self):
        return calculate_fingerprint(self.mol)

    @cached_property
    def combined(self):
        return combine_features(self.vector, self.fingerprint)

    @cached_property
    def fragments(self):
        return len(Chem.GetMolFrags(self.mol))

    def features(self, kind):
        if kind == "combined":
            return self.combined
        if kind == "descriptors":
            return self.vector
        if kind == "morgan":
            return self.fingerprint
        if kind == "esol":
            return _from_mol(self.mol)
        if kind == "dummy":
            return np.zeros(1, dtype=np.float64)
        raise ValueError(f"Неизвестный набор признаков {kind}")

    def inspect(self):
        def draw(renderer):
            renderer.DrawMolecule(self.mol)
            renderer.FinishDrawing()
            return renderer.GetDrawingText()

        return {
            "canonical_smiles": self.canonical,
            "formula": rdMolDescriptors.CalcMolFormula(self.mol),
            "atom_count": self.mol.GetNumAtoms(),
            "fragment_count": self.fragments,
            "formal_charge": Chem.GetFormalCharge(self.mol),
            "descriptors": self.descriptors,
            "structure_svg": draw(Draw.MolDraw2DSVG(500, 500)),
            "structure_png": draw(Draw.MolDraw2DCairo(500, 500)),
        }
