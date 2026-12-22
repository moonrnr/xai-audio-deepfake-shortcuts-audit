import pandas as pd

from notebook_utils.checks.check_rows import check_rows

INDEX = pd.MultiIndex.from_tuples(
    [("aasist", "01_asvspoof_2019"), ("sonics_5s", "05_sonics")], names=["model", "dataset"]
)


def test_check_rows_all_ok():
    """Equal values give OK; numbers and text are compared as text."""
    rows = check_rows("rows", pd.Series([6600, 2400], index=INDEX), pd.Series([6600, 2400], INDEX))
    assert rows["status"].tolist() == ["OK", "OK"]
    assert rows["expected"].tolist() == ["6600", "2400"]
    assert rows["found"].tolist() == ["6600", "2400"]


def test_check_rows_mismatch():
    """A different found value gives "to look at"."""
    rows = check_rows(
        "version", pd.Series(["0.2.0", "0.5.0"], INDEX), pd.Series(["0.2.0", "0.4.0"], INDEX)
    )
    assert rows["status"].tolist() == ["OK", "to look at"]


def test_check_rows_missing_pair():
    """A pair missing in found gets an empty found and "to look at"."""
    found = pd.Series([0], index=INDEX[:1])
    rows = check_rows("errors", pd.Series([0, 0], INDEX), found)
    assert rows["found"].tolist() == ["0", ""]
    assert rows["status"].tolist() == ["OK", "to look at"]


def test_check_rows_columns():
    """Columns and order of the rows follow expected."""
    rows = check_rows("rows", pd.Series([1, 2], INDEX), pd.Series([2, 1], INDEX[::-1]))
    assert rows.columns.tolist() == ["model", "dataset", "check", "expected", "found", "status"]
    assert rows["model"].tolist() == ["aasist", "sonics_5s"]
    assert rows["check"].tolist() == ["rows", "rows"]
    assert rows["status"].tolist() == ["OK", "OK"]
