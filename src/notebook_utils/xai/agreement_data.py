import pandas as pd

from notebook_utils.xai.map_text import map_text

GROUP = ["dataset", "label", "model", "map"]


def agreement_data(table: pd.DataFrame) -> pd.DataFrame:
    """All the data behind the agreement of every dataset: one row per map of one recording.

    The places are counted inside one dataset, label, model and map: the smallest value has
    place 1, equal values get the mean of their places.

    :param table: The joined table of 16b or 18b with "method", "background", "share",
        "equal_share", "score_before", "score_after" and "score_change".
    :returns: Columns dataset, label, model, map, file_id, share, silence_length, score_before,
        score_after, size, place_share, place_silence_length, place_size.
    """
    data = table.assign(
        map=[map_text(m, b) for m, b in zip(table["method"], table["background"], strict=True)],
        silence_length=table["equal_share"],
        size=table["score_change"].abs(),
    )
    groups = data.groupby(GROUP, sort=False)
    for column in ["share", "silence_length", "size"]:
        data[f"place_{column}"] = groups[column].rank(method="average")
    columns = [*GROUP, "file_id", "share", "silence_length", "score_before", "score_after"]
    return data[[*columns, "size", "place_share", "place_silence_length", "place_size"]]
