import pandas as pd

from notebook_utils.report.config import OUTCOMES


def outcome_category(before: pd.Series, after: pd.Series) -> pd.Series:
    """Decision outcome of every row from matches_label_before and matches_label_after.

    :param before: True if the decision before the modification equals the label.
    :param after: True if the decision after the modification equals the label.
    :returns: "stays correct", "becomes wrong", "becomes correct" or "stays wrong" per row, as a
        categorical in the order of OUTCOMES (all four categories, also when one is not used),
        with the index of before.
    """
    names = [OUTCOMES[(bool(b), bool(a))] for b, a in zip(before, after, strict=True)]
    categories = pd.Categorical(names, categories=list(OUTCOMES.values()))
    return pd.Series(categories, index=before.index, name="outcome")
