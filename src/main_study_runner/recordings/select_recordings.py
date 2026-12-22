import pandas as pd


def select_recordings(
    recordings: pd.DataFrame, datasets: list[str], limit: int | None = None
) -> pd.DataFrame:
    """Keep the recordings of the chosen datasets and, with a limit, only the first ones of
    every label (for a trial run).

    :param recordings: List of recordings (read_recordings) with the columns dataset and label.
    :param datasets: Names of the datasets to keep.
    :param limit: Number of recordings kept per label of each dataset, in the order of the
        list; None keeps all.
    :returns: The kept rows in the order of the list, with a new index.
    :raises ValueError: If limit is not a positive number.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    selected = recordings[recordings["dataset"].isin(datasets)]
    if limit is not None:
        selected = selected.groupby(["dataset", "label"], sort=False).head(limit)
    return selected.reset_index(drop=True)
