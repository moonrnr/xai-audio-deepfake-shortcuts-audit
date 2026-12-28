import pandas as pd


def agreement_example(
    data: pd.DataFrame, model: str, dataset: str, label: str, map_name: str
) -> pd.DataFrame:
    """The recordings of one group of agreement_data, with the difference of the two places.

    :param data: agreement_data.
    :param model: e.g. "aasist".
    :param dataset: e.g. "01_asvspoof_2019".
    :param label: "bonafide" or "spoof".
    :param map_name: e.g. "feature ablation – noise" (map_text).
    :returns: Columns file_id, share, score_before, score_after, size, place_share, place_size,
        difference, difference_squared; sorted by share.
    """
    keep = (
        (data["model"] == model)
        & (data["dataset"] == dataset)
        & (data["label"] == label)
        & (data["map"] == map_name)
    )
    columns = ["file_id", "share", "score_before", "score_after", "size"]
    example = data.loc[keep, [*columns, "place_share", "place_size"]]
    example = example.assign(difference=example["place_share"] - example["place_size"])
    example["difference_squared"] = example["difference"] ** 2
    return example.sort_values("share").reset_index(drop=True)
