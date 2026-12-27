import pandas as pd

from notebook_utils.xai.config import METHOD_TEXT


def shortcut_means(
    table: pd.DataFrame, models: list[str], maps: list[tuple], by: list[str] | None = None
) -> pd.DataFrame:
    """Mean share on the shortcut per map and model, with the mean equal share.

    First the share of every map (shortcut_share_table), then the mean over the recordings, so
    every recording counts the same.

    :param table: shortcut_share_table.
    :param models: Models in the order of the columns.
    :param maps: (map name, background) pairs in the order of the rows.
    :param by: Columns that split the recordings into groups, e.g. ["label"] or
        ["dataset", "label"]; None = all recordings together.
    :returns: Columns by + map + one per model + equal_share + recordings; one row per group and
        map, e.g. map "feature ablation – zeros".
    """
    by = by or []
    names = {
        (name, background or ""): METHOD_TEXT[name] + (f" – {background}" if background else "")
        for name, background in maps
    }
    pairs = zip(table["method"], table["background"], strict=True)
    table = table.assign(
        map=pd.Categorical([names[pair] for pair in pairs], categories=list(names.values()))
    )
    means = table.pivot_table(
        index=[*by, "map"], columns="model", values="share", aggfunc="mean", observed=True
    )[models]
    groups = table.groupby([*by, "map"], observed=True)
    means["equal_share"] = groups["equal_share"].mean()
    means["recordings"] = groups["file_id"].nunique()
    means.columns.name = None
    return means.reset_index()
