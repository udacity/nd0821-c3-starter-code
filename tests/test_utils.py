import pandas as pd

from starter.utils import clean_csv


def test_clean_csv_removes_spaces(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(
        "age, workclass, education-num, salary\n"
        "39, State-gov, 13, <=50K\n",
        encoding="utf-8",
    )

    out = clean_csv(raw, tmp_path / "clean.csv")
    df = pd.read_csv(out)

    assert list(df.columns) == ["age", "workclass", "education-num", "salary"]
    assert df.loc[0, "workclass"] == "State-gov"
    assert df.loc[0, "salary"] == "<=50K"
    assert " " not in out.read_text(encoding="utf-8")
