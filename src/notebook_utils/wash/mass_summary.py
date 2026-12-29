import pandas as pd


def mass_summary(mass: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mass of the maps per group: first the mass of every map, then the mean.

    :param mass: mass_table (one or more models).
    :param by: Columns of the groups, e.g. ["model", "label"].
    :returns: One row per group, in the order of the rows: the columns of by, maps,
        mass_mean_pct, mass_min_pct, mass_median_pct, mass_max_pct, equal_share_mean_pct (in %)
        and below_equal_share (maps with a mass below the equal share of their recording).
    """
    below = mass["mass_pct"] < mass["equal_share_pct"]
    groups = mass.assign(below=below).groupby(by, sort=False)
    table = groups.agg(
        maps=("mass_pct", "size"),
        mass_mean_pct=("mass_pct", "mean"),
        mass_min_pct=("mass_pct", "min"),
        mass_median_pct=("mass_pct", "median"),
        mass_max_pct=("mass_pct", "max"),
        equal_share_mean_pct=("equal_share_pct", "mean"),
        below_equal_share=("below", "sum"),
    )
    table["below_equal_share"] = table["below_equal_share"].astype(int)
    return table.reset_index()
