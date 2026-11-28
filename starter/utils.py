"""Utility helpers for the census project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "census.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "census_clean.csv"


def clean_csv(raw_path: Path = RAW_DATA_PATH,
              clean_path: Path = CLEAN_DATA_PATH) -> Path:
    """Remove all spaces from a CSV file and write the result to a new file.

    The raw census data has a space after every comma, which ends up in
    column names (" workclass") and values (" State-gov"). No value contains
    a meaningful space, so every space is removed. Column names are kept
    as they are otherwise (e.g. "education-num").

    Inputs
    ------
    raw_path : Path
        Path to the raw CSV file.
    clean_path : Path
        Path where the cleaned CSV is written.
    Returns
    -------
    clean_path : Path
        Path of the cleaned CSV file.
    """
    raw_path, clean_path = Path(raw_path), Path(clean_path)
    text = raw_path.read_text(encoding="utf-8")
    clean_path.write_text(text.replace(" ", ""), encoding="utf-8")
    return clean_path


if __name__ == "__main__":
    out = clean_csv()
    print(f"Cleaned data written to {out.relative_to(PROJECT_ROOT)}")
