import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from main_study_explainer.output.append_explainer_log_row import append_explainer_log_row
from main_study_explainer.output.write_map_csv import write_map_csv
from main_study_explainer.output.write_raw_npz import write_raw_npz
from main_study_explainer.processing.compute_map import compute_map
from wash_fine_tuning.config import (
    GRID,
    IG_STEPS,
    MAP_MODE,
    RAW_METHODS,
    STATUS_ERROR,
    STATUS_OK,
)
from wash_fine_tuning.maps.recording_context import recording_context
from wash_fine_tuning.output.map_folder import map_folder


def map_recording(
    job: tuple,
    recording,
    model,
    model_name: str,
    paths: dict,
    audio_dir: str | Path,
    device: str,
    run_info: dict,
) -> dict:
    """One map of one recording with one method, as in run 03 (version identity, mode original,
    grid main; explained score logit bona fide - logit spoof; IG with IG_STEPS steps).

    A map whose CSV file exists is skipped. Only the methods of RAW_METHODS (Grad-CAM) get a raw
    file, written before the map, so an existing map file means that both are written. One row
    per computed map is added to the log (columns of the explainer's log); an error is written
    there with its full message and the program goes on.

    :param job: (method, map name, background or None) of config.MAP_JOBS.
    :param recording: Row with dataset, file_id and label.
    :param model: The loaded model.
    :param model_name: config.MODEL_NAME (paths and log).
    :param paths: result_paths of the model ("raw", "log"; the maps are in the folder of the
        model, next to the log).
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param device: "cuda" or "cpu".
    :param run_info: explainer_version, torch_version, captum_version, device for the log.
    :returns: {"file_id", "map", "background", "status" (ok also for a skipped map), "error",
        "new" (True if computed now)}.
    """
    method, map_name, background = job
    folder = map_folder(map_name, background)
    csv_path = Path(paths["log"]).parent / folder / f"{recording.file_id}.csv"
    result_row = {"file_id": recording.file_id, "map": map_name, "background": background or ""}
    if csv_path.is_file():
        return {**result_row, "status": STATUS_OK, "error": "", "new": False}
    row = {
        **run_info,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_name,
        "dataset": recording.dataset,
        "file_id": recording.file_id,
        "label": recording.label,
        "mode": MAP_MODE,
        # IG with another number of steps than 50 is its own method in the log, as in run 03
        "method": map_name if method == "ig" else method,
        "map": map_name,
        "background": background or "",
        "grid": GRID,
    }
    start = time.perf_counter()
    try:
        context = recording_context(
            model,
            recording.dataset,
            recording.file_id,
            audio_dir,
            device,
            with_noise=background == "noise",
        )
        row["score_recording"] = context["score_recording"]
        if background:
            row["score_background"] = context["score_background"][background]
        result = compute_map(method, map_name, background, {**context, "ig_steps": IG_STEPS})
        if method in RAW_METHODS:
            raw_path = Path(paths["raw"]) / folder / f"{recording.file_id}.npz"
            write_raw_npz(raw_path, result["raw"], result["axes"])
        write_map_csv(csv_path, result["map"], result["hz_edges"], result["s_edges"])
        row["status"] = STATUS_OK
        row["map_sum"] = float(np.nansum(result["map"]))
        row["convergence_delta"] = "" if result["delta"] is None else result["delta"]
        row["raw_shape"] = "x".join(str(size) for size in result["raw"].shape)
    except Exception as error:  # written down, the program goes on
        row["status"] = STATUS_ERROR
        row["error"] = f"{type(error).__name__}: {error}"
    row["seconds"] = round(time.perf_counter() - start, 3)
    append_explainer_log_row(paths["log"], row)
    return {**result_row, "status": row["status"], "error": row.get("error", ""), "new": True}
