from pathlib import Path

import numpy as np
import pandas as pd

from notebook_utils.xai.abs_sum_to_shape import abs_sum_to_shape
from notebook_utils.xai.importance_shares import importance_shares
from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.silence_columns import silence_columns
from notebook_utils.xai.spearman_maps import spearman_maps


def old_new_table(
    rules: dict[tuple, dict],
    maps_dir: str | Path,
    backgrounds: list[str],
    bound_times: dict[str, dict] | None = None,
    other_map: str = "occlusion",
) -> pd.DataFrame:
    """Old and new grid rule side by side: share of the importance in silence and similarity to
    the other method (Spearman of the absolute values, as in grad_cam_similarity_table).

    :param rules: (model, map name, file id, label) -> grid_rules.
    :param maps_dir: Folder of the maps of the other method (main_study_explainer_output).
    :param backgrounds: Backgrounds of the other method, e.g. ["zeros", "noise"].
    :param bound_times: file id -> speech_bound_times; recordings without bounds (songs) and
        maps without time get NaN in the silence columns.
    :param other_map: e.g. "occlusion".
    :returns: Columns model, file_id, label, map, silence_time_share, silence_old, silence_new
        and spearman_<background>_old / _new for every background.
    """
    bound_times = bound_times or {}
    rows = []
    for (model_name, map_name, file_id, label), one in rules.items():
        row = {"model": model_name, "file_id": file_id, "label": label, "map": map_name}
        silence = None
        if file_id in bound_times and one["new"].shape[1] > 1:
            silence = silence_columns(one["grid"]["s_edges"], bound_times[file_id])
        row["silence_time_share"] = np.nan if silence is None else 100 * silence.mean()
        for rule in ("old", "new"):
            shares = importance_shares(one[rule], "time")
            row[f"silence_{rule}"] = np.nan if silence is None else shares[silence].sum()
        for background in backgrounds:
            other = read_map(maps_dir, model_name, other_map, background, file_id)["values"]
            for rule in ("old", "new"):
                grid_map = one[rule]
                row[f"spearman_{background}_{rule}"] = spearman_maps(
                    np.abs(grid_map), abs_sum_to_shape(other, grid_map.shape)
                )
        rows.append(row)
    return pd.DataFrame(rows)
