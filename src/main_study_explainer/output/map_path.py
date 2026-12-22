from pathlib import Path

from main_study_explainer.config import MODELS


def map_path(
    base_dir: str | Path,
    model_name: str,
    map_name: str,
    background: str | None,
    grid_name: str,
    mode: str,
    file_id: str,
    suffix: str,
) -> Path:
    """Path of one map (.csv) or raw result (.npz).

    :param base_dir: Folder of the maps (--output-dir) or of the raw results.
    :param model_name: Key of config.MODELS.
    :param map_name: "occlusion", "ig", "grad_cam", "grad_cam_time" or "grad_cam_frequency".
    :param background: "zeros" or "noise"; None for Grad-CAM (no background).
    :param grid_name: "main" or "fine".
    :param mode: "original" or "full".
    :param file_id: File id of the recording.
    :param suffix: ".csv" or ".npz".
    :returns: <base_dir>/<model folder>/<map>_<background>_<grid>_<mode>/<file_id><suffix>,
        e.g. .../01_aasist/occlusion_noise_main_original/LA_E_8983191.csv.
    """
    parts = [map_name] + ([background] if background else []) + [grid_name, mode]
    folder = Path(base_dir) / MODELS[model_name]["folder"] / "_".join(parts)
    return folder / f"{file_id}{suffix}"
