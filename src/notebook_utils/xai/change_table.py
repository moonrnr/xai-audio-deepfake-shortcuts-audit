import pandas as pd


def change_table(
    pairs: pd.DataFrame, group: str, order: dict[str, list[str]], models: list[str]
) -> pd.DataFrame:
    """Number of recordings per change of the decision (before -> after), for every model.

    :param pairs: 13b pairs with the columns model, change (e.g. "real -> fake") and group.
    :param group: Column of the groups of rows, e.g. "label" (speech) or "run" (songs).
    :param order: Value of group -> its changes in the order of the rows; every change gets a
        row, also with 0 recordings.
    :param models: Models in the order of the columns.
    :returns: One row per value of group and change and one row "together" (the sum) after every
        value of group, with the columns group, change and one column per model.
    :raises ValueError: If pairs has a value of group or a change that is not in order.
    """
    counts = pd.crosstab([pairs[group], pairs["change"]], pairs["model"])
    parts = []
    for value, changes in order.items():
        index = pd.MultiIndex.from_product([[value], changes], names=[group, "change"])
        part = counts.reindex(index=index, columns=models, fill_value=0)
        part.loc[(value, "together"), :] = part.sum()
        parts.append(part)
    table = pd.concat(parts).astype(int)
    together = table.xs("together", level="change")
    if together.to_numpy().sum() != counts.reindex(columns=models).to_numpy().sum():
        raise ValueError("pairs has a group or a change that is not in order")
    return table.reset_index().rename_axis(columns=None)
