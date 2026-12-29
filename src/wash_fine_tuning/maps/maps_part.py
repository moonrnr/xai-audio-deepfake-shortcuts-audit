from pathlib import Path

import pandas as pd

from wash_fine_tuning.maps.grad_cam_recording import grad_cam_recording
from wash_fine_tuning.output.part_summary import part_summary


def maps_part(
    recordings: pd.DataFrame,
    model,
    model_name: str,
    paths: dict,
    audio_dir: str | Path,
    device: str,
    run_info: dict,
) -> dict:
    """Part maps: the Grad-CAM map of every recording (grad_cam_recording); maps that exist are
    skipped, so the same command continues an interrupted run.

    :param recordings: The recordings (file_id, label).
    :param model: The loaded model.
    :param model_name: "aasist_l" or "aasist".
    :param paths: stage_1_paths of the model.
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param device: "cuda" or "cpu".
    :param run_info: Values of the log rows (grad_cam_recording).
    :returns: part_summary of the part (ready = maps that are there).
    """
    maps_dir = Path(paths["maps"])
    done = sum((maps_dir / f"{file_id}.csv").is_file() for file_id in recordings["file_id"])
    print(f"maps: {len(recordings)} Grad-CAM maps, {done} already there", flush=True)
    rows = [
        grad_cam_recording(recording, model, model_name, paths, audio_dir, device, run_info)
        for recording in recordings.itertuples(index=False)
    ]
    return part_summary("maps", rows, len(recordings), ["file_id"])
