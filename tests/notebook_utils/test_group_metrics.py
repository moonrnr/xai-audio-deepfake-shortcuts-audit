import pandas as pd
import pytest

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


def test_group_metrics_values():
    """Shares in %, change in percentage points, median of score_change (hand-computed)."""
    metrics = group_metrics(table(), ["model"]).set_index("model")
    assert metrics.loc["b", "n"] == 4
    assert metrics.loc["b", "decisions_changed_pct"] == pytest.approx(25.0)
    assert metrics.loc["b", "accuracy_before_pct"] == pytest.approx(75.0)
    assert metrics.loc["b", "accuracy_after_pct"] == pytest.approx(50.0)
    assert metrics.loc["b", "accuracy_change_pp"] == pytest.approx(-25.0)
    assert metrics.loc["b", "median_score_change"] == pytest.approx(1.5)
    assert metrics.loc["a", "decisions_changed_pct"] == pytest.approx(100.0)
    assert metrics.loc["a", "accuracy_change_pp"] == pytest.approx(0.0)
    assert metrics.loc["a", "median_score_change"] == pytest.approx(0.0)


def test_group_metrics_columns_and_order():
    """Groups in the order they first appear, columns of by first."""
    metrics = group_metrics(table(), ["model"])
    assert metrics["model"].tolist() == ["b", "a"]
    assert metrics.columns.tolist() == [
        "model",
        "n",
        "decisions_changed_pct",
        "accuracy_before_pct",
        "accuracy_after_pct",
        "accuracy_change_pp",
        "median_score_change",
    ]


def test_group_metrics_two_columns():
    """Groups from two columns: one row per combination."""
    rows = table().assign(label=["x", "y", "x", "y", "x", "x"])
    metrics = group_metrics(rows, ["model", "label"])
    assert list(zip(metrics["model"], metrics["label"], metrics["n"], strict=True)) == [
        ("b", "x", 2),
        ("b", "y", 2),
        ("a", "x", 2),
    ]
