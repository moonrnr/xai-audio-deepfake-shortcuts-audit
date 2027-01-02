import pandas as pd


def in_recordings(table: pd.DataFrame, recordings: pd.DataFrame) -> pd.Series:
    """Which rows of a table belong to the recordings of a list. A recording is its dataset and
    file_id, because the same file_id may appear in two datasets.

    :param table: Rows with the columns dataset and file_id.
    :param recordings: The list, with the columns dataset and file_id.
    :returns: True / False per row of table, with the index of table.
    """
    keys = set(zip(recordings["dataset"], recordings["file_id"], strict=True))
    return pd.Series(
        [key in keys for key in zip(table["dataset"], table["file_id"], strict=True)],
        index=table.index,
        dtype=bool,
    )
