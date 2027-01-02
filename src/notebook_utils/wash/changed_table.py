import pandas as pd


def changed_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """How many decisions change when the silence is removed, per model, mode and label.

    :param pairs: score_pairs.
    :returns: One row per model, mode and label, in the order of the pairs: model, mode, label,
        recordings, changed, changed_pct (changed / recordings, in %), bonafide_to_spoof,
        spoof_to_bonafide, no_change (numbers of recordings).
    """
    rows = []
    for (model, mode, label), part in pairs.groupby(["model", "mode", "label"], sort=False):
        directions = part["direction"].value_counts()
        rows.append(
            {
                "model": model,
                "mode": mode,
                "label": label,
                "recordings": len(part),
                "changed": int(part["changed"].sum()),
                "changed_pct": 100 * part["changed"].mean(),
                "bonafide_to_spoof": int(directions.get("bona fide -> spoof", 0)),
                "spoof_to_bonafide": int(directions.get("spoof -> bona fide", 0)),
                "no_change": int(directions.get("no change", 0)),
            }
        )
    return pd.DataFrame(rows)
