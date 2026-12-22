import pandas as pd
import pytest

from notebook_utils.report.group_counts import group_counts
from notebook_utils.report.group_metrics import group_metrics


def table():
    """Four rows of model "b" (first in the table) and two of model "a"."""
    return pd.DataFrame(
        {
            "model": ["b", "b", "b", "b", "a", "a"],
            "decision_changed": [True, False, False, False, True, True],
            "matches_label_before": [True, True, True, False, True, False],
            "matches_label_after": [False, True, True, False, False, True],
            "score_change": [-4.0, 1.0, 2.0, 3.0, 0.5, -0.5],
        }
    )


def test_group_counts_values():
    """Numbers of rows with True, and the change after - before (hand-computed)."""
    counts = group_counts(table(), ["model"]).set_index("model")
    assert counts.loc["b"].tolist() == [4, 1, 3, 2, -1]
    assert counts.loc["a"].tolist() == [2, 2, 1, 1, 0]


def test_group_counts_columns_and_order():
    """Groups in the order they first appear, columns of by first, whole numbers."""
    rows = table().assign(label=["x", "y", "x", "y", "x", "x"])
    counts = group_counts(rows, ["model", "label"])
    assert counts.columns.tolist() == [
        "model",
        "label",
        "n",
        "decisions_changed_n",
        "correct_before_n",
        "correct_after_n",
        "correct_change_n",
    ]
    assert list(zip(counts["model"], counts["label"], counts["n"], strict=True)) == [
        ("b", "x", 2),
        ("b", "y", 2),
        ("a", "x", 2),
    ]
    assert all(pd.api.types.is_integer_dtype(counts[c]) for c in counts.columns[2:])


def test_group_counts_match_group_metrics():
    """count / n * 100 gives the shares of group_metrics."""
    counts = group_counts(table(), ["model"]).set_index("model")
    metrics = group_metrics(table(), ["model"]).set_index("model")
    share = counts["decisions_changed_n"] / counts["n"] * 100
    assert share.tolist() == pytest.approx(metrics["decisions_changed_pct"].tolist())
    change = counts["correct_change_n"] / counts["n"] * 100
    assert change.tolist() == pytest.approx(metrics["accuracy_change_pp"].tolist())
