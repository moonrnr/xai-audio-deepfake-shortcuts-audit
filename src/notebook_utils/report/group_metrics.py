import pandas as pd


def group_metrics(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Metrics of the before / after table per group, unrounded.

    :param table: Rows of a 13b before / after table (decision_changed, matches_label_before,
        matches_label_after, score_change).
    :param by: Columns that define the groups, e.g. ["model", "run"].
    :returns: One row per group, in the order the groups first appear in table, with the columns
        of by and n (rows), decisions_changed_pct (share of decision_changed, %),
        accuracy_before_pct and accuracy_after_pct (share of matches_label_*, %),
        accuracy_change_pp (after - before, percentage points) and median_score_change.
    """
    metrics = table.groupby(by, sort=False, observed=True).agg(
        n=("decision_changed", "size"),
        decisions_changed_pct=("decision_changed", "mean"),
        accuracy_before_pct=("matches_label_before", "mean"),
        accuracy_after_pct=("matches_label_after", "mean"),
        median_score_change=("score_change", "median"),
    )
    percent = ["decisions_changed_pct", "accuracy_before_pct", "accuracy_after_pct"]
    metrics[percent] = metrics[percent] * 100
    metrics["accuracy_change_pp"] = metrics["accuracy_after_pct"] - metrics["accuracy_before_pct"]
    columns = ["n", *percent, "accuracy_change_pp", "median_score_change"]
    return metrics[columns].reset_index()
