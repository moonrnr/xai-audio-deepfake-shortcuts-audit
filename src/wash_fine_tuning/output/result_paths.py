from pathlib import Path


def result_paths(
    output_dir: str | Path, raw_dir: str | Path | None, model_name: str
) -> dict[str, Path | None]:
    """Paths of the results of the model.

    :param output_dir: Folder of the CSV results (--output-dir).
    :param raw_dir: Folder of the raw Grad-CAM results (--raw-dir); None without the part maps.
    :param model_name: config.MODEL_NAME.
    :returns: {"scores": <output_dir>/<model>/<model>_scores.csv,
        "log": <output_dir>/<model>/<model>_explainer_log.csv (one row per map; the map folders
        <map>_<background>_main_original are next to it),
        "raw": <raw_dir>/<model> (one folder per map with raw files), or None}.
    """
    model_dir = Path(output_dir) / model_name
    return {
        "scores": model_dir / f"{model_name}_scores.csv",
        "log": model_dir / f"{model_name}_explainer_log.csv",
        "raw": None if raw_dir is None else Path(raw_dir) / model_name,
    }
