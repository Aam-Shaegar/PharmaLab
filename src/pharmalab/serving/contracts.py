from pathlib import Path

PROPERTY = "aqueous_solubility"
TARGET = "log10_molar_solubility"
VERSION = "1.0.0"
RELEASE_PATH = Path("artifacts/releases")
TRUST_FILE = Path(__file__).with_name("release_lock.json")
MAX_BYTES = 4096
MAX_ATOMS = 512
MAX_BATCH = 32
MAX_NEIGHBORS = 20
