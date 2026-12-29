from pathlib import Path

from wash_fine_tuning.config import MAP_FOLDER


def stage_1_paths(output_dir: str | Path, raw_dir: str | Path, model_name: str) -> dict[str, Path]:
    """Paths of the results of one model.

    :param output_dir: Folder of the CSV results (--output-dir).
    :param raw_dir: Folder of the raw Grad-CAM results (--raw-dir).
    :param model_name: "aasist_l" or "aasist".
    :returns: {"scores": <output_dir>/<model>/<model>_scores.csv,
        "maps": <output_dir>/<model>/grad_cam_main_original (one CSV per recording),
        "raw": <raw_dir>/<model>/grad_cam_main_original (one .npz per recording),
        "log": <output_dir>/<model>/<model>_explainer_log.csv (one row per map),
        "times": <output_dir>/<model>/<model>_map_times.csv}.
    """
    model_dir = Path(output_dir) / model_name
    return {
        "scores": model_dir / f"{model_name}_scores.csv",
        "maps": model_dir / MAP_FOLDER,
        "raw": Path(raw_dir) / model_name / MAP_FOLDER,
        "log": model_dir / f"{model_name}_explainer_log.csv",
        "times": model_dir / f"{model_name}_map_times.csv",
    }
