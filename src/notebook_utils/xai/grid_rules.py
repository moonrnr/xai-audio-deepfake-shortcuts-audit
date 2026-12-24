from pathlib import Path

from main_study_explainer.config import MODELS
from main_study_explainer.grid.coarse_to_grid import coarse_to_grid
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.grid.raw_to_coarse import raw_to_coarse
from notebook_utils.xai.coarse_to_grid_middle import coarse_to_grid_middle
from notebook_utils.xai.read_raw import read_raw


def grid_rules(raw_dir: str | Path, model_name: str, map_name: str, file_id: str) -> dict:
    """One saved raw Grad-CAM result on the common grid with the old rule (value in the middle,
    explainer 0.2.0) and with the new rule (mean of the covered raw cells, explainer 0.3.0).

    :param raw_dir: Folder of the raw results (outputs/main_study/main_study_explainer_raw).
    :param model_name: Key of config.MODELS.
    :param map_name: "grad_cam", "grad_cam_time" or "grad_cam_frequency".
    :param file_id: File id as text.
    :returns: {"values", "hz_edges", "s_edges"} of the raw result (raw_to_coarse; wav2vec
        already averaged over its rows, None on a missing axis), "grid" (make_grid), "old" and
        "new" (maps on the grid).
    """
    input_samples = MODELS[model_name]["input_samples"]
    raw = read_raw(raw_dir, model_name, map_name, None, file_id)
    values, hz_edges, s_edges = raw_to_coarse(raw, input_samples)
    grid = make_grid(input_samples, model_name, "main")
    return {
        "values": values,
        "hz_edges": hz_edges,
        "s_edges": s_edges,
        "grid": grid,
        "old": coarse_to_grid_middle(values, hz_edges, s_edges, grid),
        "new": coarse_to_grid(values, hz_edges, s_edges, grid),
    }
