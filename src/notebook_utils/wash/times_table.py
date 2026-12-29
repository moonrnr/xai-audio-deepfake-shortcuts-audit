import pandas as pd


def times_table(times: pd.DataFrame, n_maps: int) -> pd.DataFrame:
    """Time of one map per method and background.

    :param times: Rows of the times file with status ok (map, background, seconds).
    :param n_maps: Number of maps for the last column, e.g. 5,160 (list A).
    :returns: One row per map and background, in the order of the rows: map, background,
        recordings, mean_s, median_s (seconds), times_grad_cam (mean / mean of Grad-CAM) and
        hours_for_<n_maps>_maps (mean x n_maps, in hours).
    """
    times = times.assign(background=times["background"].fillna(""))
    table = times.groupby(["map", "background"], sort=False)["seconds"].agg(
        recordings="size", mean_s="mean", median_s="median"
    )
    table = table.reset_index()
    grad_cam = table.loc[table["map"] == "grad_cam", "mean_s"]
    table["times_grad_cam"] = table["mean_s"] / grad_cam.iloc[0] if len(grad_cam) else float("nan")
    table[f"hours_for_{n_maps}_maps"] = table["mean_s"] * n_maps / 3600
    return table
