from pathlib import Path

import numpy as np
import pandas as pd

from main_study_explainer.config import MODELS
from notebook_utils.xai.importance_shares import importance_shares
from notebook_utils.xai.read_map import read_map


def ablation_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    occlusion_dir: str | Path,
    ablation_dir: str | Path,
    backgrounds: list[str],
) -> pd.DataFrame:
    """Occlusion next to feature ablation: where and how much do the two maps differ?

    Both hide the same cells with the same background. Only the highest band (feature ablation
    adds the 8000 Hz line to it) and, for SONICS, the last column (the last moment in time)
    should differ; every other cell should be equal.

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models that explained these recordings.
    :param occlusion_dir: Folder of the occlusion maps (main_study_explainer_output).
    :param ablation_dir: Folder of the feature ablation maps (main_study_explainer_output_run_02).
    :param backgrounds: e.g. ["zeros", "noise"].
    :returns: Columns model, dataset, file_id, label, background, map_abs_max (largest absolute
        value of the occlusion map), other_cells_max_diff, top_band_max_diff,
        last_column_max_diff (NaN for speech), largest_diff_pct (largest difference in % of
        map_abs_max), top_band_share_occlusion, top_band_share_ablation (share of the importance
        in the highest band in %, importance_shares).
    """
    rows = []
    for model_name in model_names:
        sonics = MODELS[model_name].get("input") == "sonics"
        for recording in recordings.itertuples():
            for background in backgrounds:
                occlusion, ablation = (
                    read_map(folder, model_name, name, background, recording.file_id)["values"]
                    for folder, name in (
                        (occlusion_dir, "occlusion"),
                        (ablation_dir, "feature_ablation"),
                    )
                )
                difference = np.abs(ablation - occlusion)
                others = difference[:-1, :-1] if sonics else difference[:-1, :]
                map_max = float(np.nanmax(np.abs(occlusion)))
                rows.append(
                    {
                        "model": model_name,
                        "dataset": recording.dataset,
                        "file_id": recording.file_id,
                        "label": recording.label,
                        "background": background,
                        "map_abs_max": map_max,
                        "other_cells_max_diff": float(np.nanmax(others)),
                        "top_band_max_diff": float(np.nanmax(difference[-1, :])),
                        "last_column_max_diff": (
                            float(np.nanmax(difference[:, -1])) if sonics else np.nan
                        ),
                        "largest_diff_pct": 100 * float(np.nanmax(difference)) / map_max,
                        "top_band_share_occlusion": importance_shares(occlusion, "frequency")[-1],
                        "top_band_share_ablation": importance_shares(ablation, "frequency")[-1],
                    }
                )
    return pd.DataFrame(rows)
