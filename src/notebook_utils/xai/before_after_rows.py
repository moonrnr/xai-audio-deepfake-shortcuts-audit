from pathlib import Path

import pandas as pd

from main_study_explainer.config import MODELS
from notebook_utils.xai.colour_limit import colour_limit
from notebook_utils.xai.read_map import read_map

# the maps of one figure from top to bottom: map name, background, title, label of the scale
MAP_ROWS = [
    ("feature_ablation", "zeros", "feature ablation – zeros", "score change"),
    ("feature_ablation", "noise", "feature ablation – noise", "score change"),
    ("ig_200", "zeros", "Integrated Gradients (200 steps) – zeros", "contribution to the score"),
    ("ig_200", "noise", "Integrated Gradients (200 steps) – noise", "contribution to the score"),
]
GRAD_CAM_ROWS = {
    "speech": [("grad_cam", None, "Grad-CAM", "Grad-CAM value")],
    "song": [
        ("grad_cam_time", None, "Grad-CAM – time", "Grad-CAM value"),
        ("grad_cam_frequency", None, "Grad-CAM – frequency", "Grad-CAM value"),
    ],
}


def before_after_rows(
    case: pd.Series,
    before_dir: str | Path,
    after_dir: str | Path,
    modes: tuple[str, str] = ("original", "original"),
    ends_s: tuple[float | None, float | None] = (None, None),
) -> list[dict]:
    """The map rows of one case: every map before (left) and after (right) the modification, or
    in the mode original (left) and full (right).

    One colour limit for all maps with the same map name (feature ablation: zeros and noise,
    before and after = 4 maps; Grad-CAM: before and after = 2 maps), so they can be compared.

    :param case: Row of a table of notebook 15b (model, file_id).
    :param before_dir: Folder of the maps before the modification (run 03).
    :param after_dir: Folder of the maps after the modification (run 04).
    :param modes: Mode of the maps left and right (read_map).
    :param ends_s: End of the time axis of the maps left and right (read_map); None = 4.04 s.
    :returns: List of {"name", "title", "maps": [before, after], "limit", "kind",
        "colorbar_label"}; kind = "cells" (time and frequency), "time bars" (only time) or
        "frequency bars" (only frequency).
    """
    kind_of_model = "song" if MODELS[case["model"]].get("input") == "sonics" else "speech"
    rows = []
    for map_name, background, title, colorbar_label in MAP_ROWS + GRAD_CAM_ROWS[kind_of_model]:
        maps = [
            read_map(
                folder, case["model"], map_name, background, case["file_id"], "main", mode, end
            )
            for folder, mode, end in zip((before_dir, after_dir), modes, ends_s, strict=True)
        ]
        n_rows, n_columns = maps[0]["values"].shape
        kind = "time bars" if n_rows == 1 else "frequency bars" if n_columns == 1 else "cells"
        rows.append(
            {
                "name": map_name,
                "title": title,
                "maps": maps,
                "kind": kind,
                "colorbar_label": colorbar_label,
            }
        )
    for row in rows:
        same_name = [
            one_map["values"]
            for other in rows
            if other["name"] == row["name"]
            for one_map in other["maps"]
        ]
        row["limit"] = colour_limit(same_name)
    return rows
