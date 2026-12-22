import pandas as pd


def check_rows(check: str, expected: pd.Series, found: pd.Series) -> pd.DataFrame:
    """Summary rows of one check: expected and found value per model and dataset, and a status.

    :param check: Name of the check, e.g. "rows".
    :param expected: Expected value per (model, dataset), as the index.
    :param found: Found value per (model, dataset); a pair missing here gets an empty found.
    :returns: One row per pair of expected, in its order, with the columns model, dataset,
        check, expected, found (both as text) and status ("OK" if found equals expected as
        text, otherwise "to look at").
    """
    rows = pd.DataFrame(
        {
            "check": check,
            "expected": expected.astype(str),
            # to text before reindex, so integers do not become floats ("0.0") on a missing pair
            "found": found.astype(str).reindex(expected.index, fill_value=""),
        },
        index=expected.index,
    )
    rows["status"] = (rows["found"] == rows["expected"]).map({True: "OK", False: "to look at"})
    return rows.rename_axis(["model", "dataset"]).reset_index()
