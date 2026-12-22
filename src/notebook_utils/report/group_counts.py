import pandas as pd


def group_counts(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Numbers of rows of the before / after table per group (counts, not shares).

    :param table: Rows of a 13b before / after table (decision_changed, matches_label_before,
        matches_label_after).
    :param by: Columns that define the groups, e.g. ["model", "run"].
    :returns: One row per group, in the order the groups first appear in table, with the columns
        of by and n (rows), decisions_changed_n (rows with decision_changed),
        correct_before_n and correct_after_n (rows with matches_label_*) and correct_change_n
        (after - before).
    """
    counts = table.groupby(by, sort=False, observed=True).agg(
        n=("decision_changed", "size"),
        decisions_changed_n=("decision_changed", "sum"),
        correct_before_n=("matches_label_before", "sum"),
        correct_after_n=("matches_label_after", "sum"),
    )
    counts = counts.astype(int)
    counts["correct_change_n"] = counts["correct_after_n"] - counts["correct_before_n"]
    return counts.reset_index()
