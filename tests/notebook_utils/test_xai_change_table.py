import pandas as pd
import pytest

from notebook_utils.xai.change_table import change_table

ORDER = {"bonafide": ["real -> fake", "real -> real"], "spoof": ["fake -> fake", "fake -> real"]}


def pairs():
    """Model a: 2 bona fide (1 real -> fake), 1 spoof; model b: 1 bona fide."""
    return pd.DataFrame(
        {
            "model": ["a", "a", "a", "b"],
            "label": ["bonafide", "bonafide", "spoof", "bonafide"],
            "change": ["real -> fake", "real -> real", "fake -> fake", "real -> fake"],
        }
    )


def test_change_table_counts_zero_rows_and_together():
    """All rows of order (also 0), a sum row per label, models in the given order (by hand)."""
    table = change_table(pairs(), "label", ORDER, ["b", "a"])
    assert table.columns.tolist() == ["label", "change", "b", "a"]
    assert table.values.tolist() == [
        ["bonafide", "real -> fake", 1, 1],
        ["bonafide", "real -> real", 0, 1],
        ["bonafide", "together", 1, 2],
        ["spoof", "fake -> fake", 0, 1],
        ["spoof", "fake -> real", 0, 0],
        ["spoof", "together", 0, 1],
    ]


def test_change_table_change_not_in_order():
    """A change that has no row would be lost, so it is an error."""
    rows = pairs().assign(change=["real -> fake", "real -> real", "real -> real", "real -> fake"])
    with pytest.raises(ValueError):
        change_table(rows, "label", ORDER, ["a", "b"])
