import pandas as pd

from notebook_utils.report.outcome_category import outcome_category


def test_outcome_category_four_cases():
    """Each combination of before / after gives its outcome name."""
    before = pd.Series([True, True, False, False])
    after = pd.Series([True, False, True, False])
    outcome = outcome_category(before, after)
    expected = ["stays correct", "becomes wrong", "becomes correct", "stays wrong"]
    assert outcome.tolist() == expected


def test_outcome_category_keeps_all_categories_and_index():
    """All four categories are kept in order, also unused ones; the index is the one of before."""
    before = pd.Series([True, True], index=[10, 20])
    after = pd.Series([True, True], index=[10, 20])
    outcome = outcome_category(before, after)
    assert outcome.index.tolist() == [10, 20]
    assert outcome.cat.categories.tolist() == [
        "stays correct",
        "becomes wrong",
        "becomes correct",
        "stays wrong",
    ]
    assert outcome.value_counts(sort=False).tolist() == [2, 0, 0, 0]


def test_outcome_category_numpy_bools():
    """Booleans read from a CSV (numpy bool) work as well."""
    table = pd.DataFrame({"before": [True, False], "after": [False, False]})
    outcome = outcome_category(table["before"], table["after"])
    assert outcome.tolist() == ["becomes wrong", "stays wrong"]
