import pandas as pd

from notebook_utils.checks.check_rows import check_rows


def count_row(check: str, model: str, expected, found) -> pd.DataFrame:
    """One check row of a count: expected and found number, OK when they are equal.

    :param check: Name of the check, e.g. "score rows".
    :param model: "aasist_l" or "aasist".
    :param expected: Expected value, e.g. 1200.
    :param found: Found value.
    :returns: One row with the columns check, model, expected, found, status (check_rows).
    """
    index = pd.MultiIndex.from_tuples([(model, "")])
    rows = check_rows(check, pd.Series([expected], index), pd.Series([found], index))
    return rows[["check", "model", "expected", "found", "status"]]
