from pathlib import Path

import pandas as pd

from notebook_utils.xai.chance_band import chance_band
from notebook_utils.xai.grad_cam_similarity_table import grad_cam_similarity_table
from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.similarity_table import similarity_table


def methods_similarity_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    maps_dir: str | Path,
    grad_cam_maps: list[str],
    backgrounds: list[str],
    n_maps: int = 1000,
) -> pd.DataFrame:
    """Similarity of every two methods (occlusion - IG, occlusion - Grad-CAM, IG - Grad-CAM)
    with the range of similarity by chance (chance_band).

    The values come from similarity_table and grad_cam_similarity_table. For the band the random
    maps replace IG (occlusion - IG) or occlusion and IG (the Grad-CAM pairs), so the band of a
    Grad-CAM pair is the same for zeros and noise.

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models of one type.
    :param maps_dir: Folder of the maps (main_study_explainer_output).
    :param grad_cam_maps: ["grad_cam"] or ["grad_cam_time", "grad_cam_frequency"] (SONICS).
    :param backgrounds: e.g. ["zeros", "noise"].
    :param n_maps: Number of random maps per band.
    :returns: Columns model, dataset, file_id, label, pair, axis, background, spearman, n_cells,
        chance_low, chance_high, inside_band (True = the similarity can be a coincidence).
    """
    first = similarity_table(recordings, model_names, maps_dir, "occlusion", "ig", backgrounds)
    first = first.assign(pair="occlusion – IG", axis="time + frequency")
    bands = [
        chance_band(
            read_map(maps_dir, row.model, "occlusion", row.background, row.file_id)["values"],
            row.model,
            row.file_id,
            n_maps,
        )
        for row in first.itertuples()
    ]
    parts = [first.assign(chance_low=[b[0] for b in bands], chance_high=[b[1] for b in bands])]
    for other, pair in (("occlusion", "occlusion – Grad-CAM"), ("ig", "IG – Grad-CAM")):
        for map_name in grad_cam_maps:
            part = grad_cam_similarity_table(
                recordings, model_names, maps_dir, map_name, backgrounds, other_map=other
            ).assign(pair=pair, grad_cam_map=map_name)
            parts.append(part)
    grad_cam = pd.concat(parts[1:], ignore_index=True)
    keys = grad_cam[["model", "file_id", "grad_cam_map"]].drop_duplicates()
    band_of = {
        (row.model, row.file_id, row.grad_cam_map): chance_band(
            read_map(maps_dir, row.model, row.grad_cam_map, None, row.file_id)["values"],
            row.model,
            row.file_id,
            n_maps,
        )
        for row in keys.itertuples()
    }
    grad_cam_bands = [
        band_of[(row.model, row.file_id, row.grad_cam_map)] for row in grad_cam.itertuples()
    ]
    grad_cam = grad_cam.drop(columns="grad_cam_map").assign(
        chance_low=[b[0] for b in grad_cam_bands], chance_high=[b[1] for b in grad_cam_bands]
    )
    table = pd.concat([parts[0], grad_cam], ignore_index=True)
    table["inside_band"] = table["spearman"].between(table["chance_low"], table["chance_high"])
    columns = ["model", "dataset", "file_id", "label", "pair", "axis", "background"]
    columns += ["spearman", "n_cells", "chance_low", "chance_high", "inside_band"]
    return table[columns]
