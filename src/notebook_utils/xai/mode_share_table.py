import pandas as pd


def mode_share_table(
    original: pd.DataFrame, full: pd.DataFrame, models: list[str], by: list[str] | None = None
) -> pd.DataFrame:
    """The mean shares of the mode original and the mode full next to each other (18a).

    :param original: shortcut_means of the mode original (16a).
    :param full: shortcut_means of the mode full, with the same groups.
    :param models: Models in the order of the rows.
    :param by: Columns of a group besides the map, e.g. ["label"].
    :returns: One row per group, map and model: by, map, model, original, full, difference
        (full minus original), equal_original, equal_full; the maps and models in the order of
        the input, the groups sorted.
    """
    keys = [*(by or []), "map"]

    def long(means: pd.DataFrame, mode: str) -> pd.DataFrame:
        table = means.melt(
            id_vars=[*keys, "equal_share"], value_vars=models, var_name="model", value_name=mode
        )
        return table.rename(columns={"equal_share": f"equal_{mode}"})

    table = long(original, "original").merge(
        long(full, "full"), on=[*keys, "model"], validate="one_to_one"
    )
    table["difference"] = table["full"] - table["original"]
    # the maps and models keep their order (not sorted by name)
    table["map"] = pd.Categorical(table["map"], categories=list(dict.fromkeys(original["map"])))
    table["model"] = pd.Categorical(table["model"], categories=models)
    table = table.sort_values([*keys, "model"], ignore_index=True)
    table = table.astype({"map": str, "model": str})
    columns = ["original", "full", "difference", "equal_original", "equal_full"]
    return table[[*keys, "model", *columns]]
