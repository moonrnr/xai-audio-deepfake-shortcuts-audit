import pandas as pd

from notebook_utils.wash.changed_table import changed_table
from notebook_utils.wash.dependence_table import dependence_table


def summary_values(pairs: pd.DataFrame) -> pd.DataFrame:
    """The main numbers of the dependence on silence in one long table: EER with and without
    silence (in %) and the changed decisions of bona fide and of spoof (numbers of recordings).

    :param pairs: score_pairs.
    :returns: Columns model, mode, measure, value; per model and mode four rows, in this order:
        "EER with silence [%]", "EER without silence [%]", "changed decisions, bona fide",
        "changed decisions, spoof".
    """
    rows = []
    changed = changed_table(pairs).set_index(["model", "mode", "label"])["changed"]
    for row in dependence_table(pairs).itertuples():
        values = {
            "EER with silence [%]": row.eer_with_pct,
            "EER without silence [%]": row.eer_without_pct,
            "changed decisions, bona fide": changed[(row.model, row.mode, "bonafide")],
            "changed decisions, spoof": changed[(row.model, row.mode, "spoof")],
        }
        rows += [
            {"model": row.model, "mode": row.mode, "measure": measure, "value": value}
            for measure, value in values.items()
        ]
    return pd.DataFrame(rows)
