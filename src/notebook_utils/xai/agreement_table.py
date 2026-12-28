import pandas as pd

from notebook_utils.xai.agreement_range import agreement_range
from notebook_utils.xai.map_text import map_text
from notebook_utils.xai.range_verdict import range_verdict
from notebook_utils.xai.spearman_maps import spearman_maps


def agreement_table(
    table: pd.DataFrame,
    words: tuple[str, str, str],
    by: list[str] | None = None,
    with_silence: bool = True,
    with_range: bool = True,
    n_draws: int = 1000,
    seed: int = 4,
) -> pd.DataFrame:
    """Agreement of every map with the size of the change, per group of recordings.

    Agreement = Spearman correlation of the share (16a) and the size of the change (|score
    change|) over the recordings of one group. With with_silence also the agreement of the
    silence length (equal_share) and the difference, and the range of the difference; without
    it the range of the agreement itself (songs).

    :param table: Rows of the 16a table with a column "size", one row per map.
    :param words: Verdict words (config.VERDICT_WORDS).
    :param by: Columns of a group, default ["model", "label"]; e.g. ["dataset", "label", "model"].
    :param with_silence: True = compare with the silence length (speech).
    :param with_range: True = range (agreement_range) and verdict (range_verdict).
    :param n_draws: Number of draws of the range.
    :param seed: Seed of the range.
    :returns: One row per group and map, in the order of the table: by, map, agreement,
        [silence_agreement, difference], [low, high, verdict].
    """
    by = by or ["model", "label"]
    rows = []
    for key, group in table.groupby([*by, "method", "background"], sort=False):
        *values, method, background = key
        row = {**dict(zip(by, values, strict=True)), "map": map_text(method, background)}
        row["agreement"] = spearman_maps(group["share"], group["size"])
        other = None
        if with_silence:
            other = group["equal_share"]
            row["silence_agreement"] = spearman_maps(other, group["size"])
            row["difference"] = row["agreement"] - row["silence_agreement"]
        if with_range:
            low, high = agreement_range(group["share"], group["size"], other, n_draws, seed)
            row.update(low=low, high=high, verdict=range_verdict(low, high, words))
        rows.append(row)
    return pd.DataFrame(rows)
