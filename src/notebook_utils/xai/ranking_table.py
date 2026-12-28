import pandas as pd


def ranking_table(agreements: pd.DataFrame, words: tuple[str, str, str]) -> pd.DataFrame:
    """Ranking of the maps for every label: the mean agreement over the models, from the highest.

    Columns: label, place, map, mean_agreement, [mean_difference], and how many models have each
    verdict. With a column "silence_agreement" (speech) the row "silence length" is added at its
    place in the order, but without a place number, so it can be compared.

    :param agreements: agreement_table (with ranges and verdicts).
    :param words: Verdict words in the order of the columns (config.VERDICT_WORDS).
    :returns: The ranking, one block per label.
    """
    with_silence = "silence_agreement" in agreements
    columns = {"mean_agreement": ("agreement", "mean")}
    if with_silence:
        columns["mean_difference"] = ("difference", "mean")
    rankings = []
    for label, group in agreements.groupby("label", sort=False):
        ranked = group.groupby("map", sort=False).agg(**columns)
        counts = pd.crosstab(group["map"], group["verdict"]).reindex(columns=list(words))
        ranked = ranked.join(counts.fillna(0).astype("Int64")).sort_values(
            "mean_agreement", ascending=False
        )
        ranked.insert(0, "place", pd.array(range(1, len(ranked) + 1), dtype="Int64"))
        if with_silence:
            silence = group.drop_duplicates("model")["silence_agreement"].mean()
            ranked.loc["silence length", "mean_agreement"] = silence
            ranked = ranked.sort_values("mean_agreement", ascending=False, kind="stable")
        ranked = ranked.reset_index().rename(columns={"index": "map"})
        ranked.insert(0, "place", ranked.pop("place"))
        ranked.insert(0, "label", label)
        rankings.append(ranked)
    return pd.concat(rankings, ignore_index=True)
