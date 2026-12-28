import pandas as pd


def agreement_columns(agreements: pd.DataFrame, by: list[str], models: list[str]) -> pd.DataFrame:
    """The agreements of agreement_table with one column per model: in every group first the
    row "silence length", then one row per map.

    :param agreements: agreement_table with by, "model", "map", "agreement" and
        "silence_agreement".
    :param by: Columns of a group without the model, e.g. ["dataset", "label"].
    :param models: Models in the order of the columns.
    :returns: Columns by, map, one per model.
    """
    rows = []
    for key, group in agreements.groupby(by, sort=False):
        head = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        silence = group.groupby("model")["silence_agreement"].first()
        rows.append({**head, "map": "silence length", **silence[models].to_dict()})
        for name, part in group.groupby("map", sort=False):
            rows.append(
                {**head, "map": name, **part.set_index("model")["agreement"][models].to_dict()}
            )
    return pd.DataFrame(rows)
