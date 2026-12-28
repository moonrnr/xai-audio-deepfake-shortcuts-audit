from pathlib import Path

import pandas as pd

from notebook_utils.xai.colour_limit import colour_limit
from notebook_utils.xai.read_map import read_map


def figure_rows(
    recording: pd.Series,
    model_names: list[str],
    output_dir: str | Path,
    map_name: str,
    backgrounds: list,
    one_column: bool = False,
    background_text: str = "cells hidden with",
) -> list[dict]:
    """Map rows of plot_xai_figure for one recording: the maps of every model.

    Every model gets one colour limit for all its backgrounds, so they can be compared.
    Normally one row per model with one map per background; with one_column=True one row per
    background (the same limit), for long inputs that need the whole width.

    :param recording: Row of pilot_recordings (dataset, file_id, label, score_<model>).
    :param model_names: Models whose maps are drawn.
    :param output_dir: Folder of the maps and logs (main_study_explainer_output).
    :param map_name: "occlusion", "ig", "grad_cam", "grad_cam_time" or "grad_cam_frequency".
    :param backgrounds: e.g. ["zeros", "noise"]; [None] for Grad-CAM.
    :param one_column: True = one map per row.
    :param background_text: Words before the background in the titles, e.g. "aasist (score
        9.73) - cells hidden with zeros"; a map without background gets only "aasist (score ..)".
    :returns: List of {"model", "backgrounds": [...], "maps": [read_map, ...], "titles": [...],
        "limit": float}.
    """
    rows = []
    for model_name in model_names:
        maps = [
            read_map(output_dir, model_name, map_name, background, recording["file_id"])
            for background in backgrounds
        ]
        limit = colour_limit([one_map["values"] for one_map in maps])
        head = f"{model_name} (score {recording[f'score_{model_name}']:.2f})"
        titles = [
            head + (f" – {background_text} {background}" if background else "")
            for background in backgrounds
        ]
        triples = list(zip(backgrounds, maps, titles, strict=True))
        groups = [[triple] for triple in triples] if one_column else [triples]
        for group in groups:
            rows.append(
                {
                    "model": model_name,
                    "backgrounds": [background for background, _, _ in group],
                    "maps": [one_map for _, one_map, _ in group],
                    "titles": [title for _, _, title in group],
                    "limit": limit,
                }
            )
    return rows
