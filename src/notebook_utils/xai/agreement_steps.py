import pandas as pd

from notebook_utils.xai.spearman_maps import spearman_maps


def agreement_steps(data: pd.DataFrame) -> pd.DataFrame:
    """The sum of the squared differences of the places and the agreement of every group.

    In every dataset, label and model first the row "silence length" (taken from the first map,
    it is the same for every map), then one row per map.

    :param data: agreement_data.
    :returns: Columns dataset, label, model, map, recordings, sum_of_squared_differences,
        agreement.
    """
    rows = []
    for (dataset, label, model), group in data.groupby(["dataset", "label", "model"], sort=False):
        head = {"dataset": dataset, "label": label, "model": model}
        first = group[group["map"] == group["map"].iloc[0]]
        squares = (first["place_silence_length"] - first["place_size"]) ** 2
        rows.append(
            {
                **head,
                "map": "silence length",
                "recordings": len(first),
                "sum_of_squared_differences": squares.sum(),
                "agreement": spearman_maps(first["silence_length"], first["size"]),
            }
        )
        for name, part in group.groupby("map", sort=False):
            squares = (part["place_share"] - part["place_size"]) ** 2
            rows.append(
                {
                    **head,
                    "map": name,
                    "recordings": len(part),
                    "sum_of_squared_differences": squares.sum(),
                    "agreement": spearman_maps(part["share"], part["size"]),
                }
            )
    return pd.DataFrame(rows)
