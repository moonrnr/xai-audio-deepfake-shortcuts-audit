import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from main_study_explainer.output.append_explainer_log_row import append_explainer_log_row
from main_study_explainer.output.write_map_csv import write_map_csv
from main_study_explainer.output.write_raw_npz import write_raw_npz
from main_study_explainer.processing.compute_map import compute_map
from wash_fine_tuning.config import DATASET, GRID, MAP_MODE, STATUS_ERROR, STATUS_OK
from wash_fine_tuning.maps.recording_context import recording_context


def grad_cam_recording(
    recording,
    model,
    model_name: str,
    paths: dict,
    audio_dir: str | Path,
    device: str,
    run_info: dict,
) -> dict:
    """The Grad-CAM map of one recording, as in run 03: layer encoder.5, explained score logit
    bona fide - logit spoof, grid main, mode original, the map CSV and the raw result.

    A map whose CSV file exists is skipped. The raw result is written before the map, so an
    existing map file means that both are written. One row per computed map is added to the log
    (columns of the explainer's log); an error is written there with its full message and the
    program goes on.

    :param recording: Row with file_id and label.
    :param model: The loaded model.
    :param model_name: "aasist_l" or "aasist" (paths and log).
    :param paths: stage_1_paths of the model ("maps", "raw", "log").
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param device: "cuda" or "cpu".
    :param run_info: explainer_version, torch_version, captum_version, device for the log.
    :returns: {"file_id", "status" (ok also for a skipped map), "error"}.
    """
    csv_path = Path(paths["maps"]) / f"{recording.file_id}.csv"
    if csv_path.is_file():
        return {"file_id": recording.file_id, "status": STATUS_OK, "error": ""}
    row = {
        **run_info,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_name,
        "dataset": DATASET,
        "file_id": recording.file_id,
        "label": recording.label,
        "mode": MAP_MODE,
        "method": "grad_cam",
        "map": "grad_cam",
        "background": "",
        "grid": GRID,
    }
    start = time.perf_counter()
    try:
        context = recording_context(model, recording.file_id, audio_dir, device, with_noise=False)
        row["score_recording"] = context["score_recording"]
        result = compute_map("grad_cam", "grad_cam", None, context)
        raw_path = Path(paths["raw"]) / f"{recording.file_id}.npz"
        write_raw_npz(raw_path, result["raw"], result["axes"])
        write_map_csv(csv_path, result["map"], result["hz_edges"], result["s_edges"])
        row["status"] = STATUS_OK
        row["map_sum"] = float(np.nansum(result["map"]))
        row["raw_shape"] = "x".join(str(size) for size in result["raw"].shape)
    except Exception as error:  # written down, the program goes on
        row["status"] = STATUS_ERROR
        row["error"] = f"{type(error).__name__}: {error}"
    row["seconds"] = round(time.perf_counter() - start, 3)
    append_explainer_log_row(paths["log"], row)
    print(
        f"   {recording.file_id}: {row['status']} ({row['seconds']} s) {row.get('error', '')}",
        flush=True,
    )
    return {"file_id": recording.file_id, "status": row["status"], "error": row.get("error", "")}
