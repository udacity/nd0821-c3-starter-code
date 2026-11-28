"""Project-wide settings shared by training, the API and the tests."""

from pathlib import Path

# Paths (resolved from the project root, so scripts work from any directory).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "census.csv"
CLEAN_DATA_PATH = DATA_DIR / "census_clean.csv"
MODEL_DIR = PROJECT_ROOT / "model"
SLICE_OUTPUT_PATH = PROJECT_ROOT / "slice_output.txt"

# Saved artifact file names (inside MODEL_DIR).
MODEL_FILE = "model.pkl"
ENCODER_FILE = "encoder.pkl"
LB_FILE = "lb.pkl"

# Reproducibility.
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Data schema.
LABEL = "salary"
CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
