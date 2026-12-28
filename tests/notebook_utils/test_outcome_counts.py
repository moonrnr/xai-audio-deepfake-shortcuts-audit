import pandas as pd

from notebook_utils.report.outcome_counts import outcome_counts


def rows():
    """Model "b" (first in the rows): 3 rows in dataset y, 1 in x; model "a": 1 row in x."""
    return pd.DataFrame(
        {
            "model": ["b", "b", "b", "b", "a"],
            "dataset": ["y", "y", "y", "x", "x"],
            "outcome": [
                "stays correct",
                "becomes wrong",
                "becomes wrong",
                "stays wrong",
                "becomes correct",
            ],
        }
    )


def test_outcome_counts_values_and_sum_row():
    """Counts per dataset in detail_order, missing datasets 0, a sum row per model (by hand)."""
    table = outcome_counts(rows(), ["model"], "dataset", ["x", "y", "z"], "all")
    assert table.columns.tolist() == [
        "model",
        "dataset",
        "recordings",
        "stays correct",
        "becomes wrong",
        "becomes correct",
        "stays wrong",
    ]
    assert table[["model", "dataset"]].values.tolist() == [
        ["b", "x"],
        ["b", "y"],
        ["b", "z"],
        ["b", "all"],
        ["a", "x"],
        ["a", "y"],
        ["a", "z"],
        ["a", "all"],
    ]
    assert table.iloc[:4, 2:].values.tolist() == [
        [1, 0, 0, 0, 1],
        [3, 1, 2, 0, 0],
        [0, 0, 0, 0, 0],
        [4, 1, 2, 0, 1],
    ]
    assert table.iloc[7, 2:].tolist() == [1, 0, 0, 1, 0]
