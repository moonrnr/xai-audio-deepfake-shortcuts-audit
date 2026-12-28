import pandas as pd


def mode_ranking_table(original: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """The rankings of the mode original (16b) and the mode full (18b) next to each other.

    :param original: ranking_table of the mode original (e.g. read from 16b_table_05).
    :param full: ranking_table of the mode full.
    :returns: One row per label and map, in the order of the mode full: label, map,
        place_original, mean_original, place_full, mean_full. The row "silence length" has no
        place.
    """
    columns = ["label", "map", "place", "mean_agreement"]

    def renamed(ranking: pd.DataFrame, mode: str) -> pd.DataFrame:
        ranking = ranking[columns].rename(
            columns={"place": f"place_{mode}", "mean_agreement": f"mean_{mode}"}
        )
        return ranking.astype({f"place_{mode}": "Int64"})

    table = renamed(full, "full").merge(
        renamed(original, "original"), on=["label", "map"], how="left", validate="one_to_one"
    )
    return table[["label", "map", "place_original", "mean_original", "place_full", "mean_full"]]
