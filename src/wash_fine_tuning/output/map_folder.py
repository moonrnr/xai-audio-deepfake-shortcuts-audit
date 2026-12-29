from wash_fine_tuning.config import GRID, MAP_MODE


def map_folder(map_name: str, background: str | None) -> str:
    """Name of the folder of one map, as in run 03 (main_study_explainer map_path):
    <map>_<background>_main_original, without the background for Grad-CAM.

    :param map_name: e.g. "grad_cam", "ig_200", "feature_ablation".
    :param background: "zeros", "noise" or None.
    :returns: e.g. "ig_200_zeros_main_original", "grad_cam_main_original".
    """
    return "_".join([map_name, *([background] if background else []), GRID, MAP_MODE])
