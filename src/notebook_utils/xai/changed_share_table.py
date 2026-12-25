import pandas as pd


def changed_share_table(
    pairs: pd.DataFrame, drawn: pd.DataFrame, runs: list[str], group: str
) -> pd.DataFrame:
    """How often the decision changed: in all recordings of the list and in the drawn ones.

    Only a check after the drawing: is the drawn list similar to the full list?

    :param pairs: 13b pairs of one mode (model, dataset, run, file_id, label, decision_changed).
    :param drawn: The drawn recordings (dataset, file_id).
    :param runs: Runs to count, e.g. ["trim_both"].
    :param group: Column that splits every model, e.g. "label" (speech) or "run" (songs).
    :returns: One row per model and value of group: model, <group>, n_all, changed_all,
        share_all (in %), n_drawn, changed_drawn, share_drawn (in %). "all" includes the drawn
        recordings.
    """
    pairs = pairs[pairs["run"].isin(runs)]
    drawn_keys = pd.MultiIndex.from_frame(drawn[["dataset", "file_id"]])
    is_drawn = pd.MultiIndex.from_frame(pairs[["dataset", "file_id"]]).isin(drawn_keys)
    rows = []
    for (model, value), part in pairs.assign(drawn=is_drawn).groupby(["model", group], sort=False):
        chosen = part[part["drawn"]]
        rows.append(
            {
                "model": model,
                group: value,
                "n_all": len(part),
                "changed_all": int(part["decision_changed"].sum()),
                "share_all": 100 * part["decision_changed"].mean(),
                "n_drawn": len(chosen),
                "changed_drawn": int(chosen["decision_changed"].sum()),
                "share_drawn": 100 * chosen["decision_changed"].mean(),
            }
        )
    return pd.DataFrame(rows)
