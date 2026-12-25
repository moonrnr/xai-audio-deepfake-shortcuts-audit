import pandas as pd

from notebook_utils.report.config import OUTCOMES


def outcome_counts(
    rows: pd.DataFrame, by: list[str], detail: str, detail_order: list[str], total_name: str
) -> pd.DataFrame:
    """Number of recordings of every decision outcome per group, with a sum row per group.

    :param rows: Rows of a 13b before / after table with the column outcome (outcome_category).
    :param by: Columns of the groups, e.g. ["label", "model"]; groups in the order they first
        appear in rows.
    :param detail: Column with one row per value inside every group, e.g. "dataset".
    :param detail_order: Values of detail in the order of the rows; values without rows get 0.
    :param total_name: Value of detail in the sum row of every group, e.g. "all datasets".
    :returns: One row per group and value of detail (in detail_order) and then the sum row, with
        the columns of by, detail, recordings and the four outcomes (in the order of OUTCOMES).
    """
    outcomes = list(OUTCOMES.values())
    parts = []
    for group, group_rows in rows.groupby(by, sort=False):
        counts = group_rows.groupby(detail)["outcome"].value_counts().unstack()
        counts = counts.reindex(index=detail_order, columns=outcomes, fill_value=0)
        counts = counts.fillna(0).astype(int)
        counts.loc[total_name] = counts.sum()
        counts.insert(0, "recordings", counts.sum(axis=1))
        counts.index.name = detail
        counts = counts.reset_index()
        for column, value in reversed(list(zip(by, group, strict=True))):
            counts.insert(0, column, value)
        parts.append(counts)
    table = pd.concat(parts, ignore_index=True)
    table.columns.name = None
    return table
