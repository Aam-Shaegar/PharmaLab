from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "raw" / "manifest.json"
DEFAULT_DATASET = MANIFEST_PATH.with_name("curated-solubility-dataset.csv")

DESCRIPTOR_COLUMNS = (
    "MolWt",
    "MolLogP",
    "MolMR",
    "HeavyAtomCount",
    "NumHAcceptors",
    "NumHDonors",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "NumValenceElectrons",
    "NumAromaticRings",
    "NumSaturatedRings",
    "NumAliphaticRings",
    "RingCount",
    "TPSA",
    "LabuteASA",
    "BalabanJ",
    "BertzCT",
)

DATASET_COLUMNS = (
    "ID",
    "Name",
    "InChI",
    "InChIKey",
    "SMILES",
    "Solubility",
    "SD",
    "Ocurrences",
    "Group",
    *DESCRIPTOR_COLUMNS,
)
