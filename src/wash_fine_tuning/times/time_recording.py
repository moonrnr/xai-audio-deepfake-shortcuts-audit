from pathlib import Path

from wash_fine_tuning.config import STATUS_ERROR, STATUS_OK, TIMED_MAPS
from wash_fine_tuning.maps.recording_context import recording_context
from wash_fine_tuning.times.timed_map import timed_map


def time_recording(
    recording, model, model_name: str, audio_dir: str | Path, device: str, device_name: str
) -> list[dict]:
    """Time of every map of config.TIMED_MAPS (9 maps) for one recording. An error of one map is
    written as an error row with its full message and the program goes on.

    :param recording: Row with file_id and label.
    :param model: The loaded model.
    :param model_name: "aasist_l" (written into the rows).
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param device: "cuda" or "cpu".
    :param device_name: GPU name or "cpu" (device_info), written into the rows.
    :returns: One row per map (config.TIME_COLUMNS).
    """
    context, setup_error = None, None
    try:
        context = recording_context(model, recording.file_id, audio_dir, device, with_noise=True)
    except Exception as error:  # every map of the recording gets this error
        setup_error = error
    rows = []
    for job in TIMED_MAPS:
        method, map_name, background, ig_steps = job
        row = {
            "model": model_name,
            "file_id": recording.file_id,
            "label": recording.label,
            "method": method,
            "map": map_name,
            "background": background,
            "ig_steps": ig_steps,
            "seconds": None,
            "status": STATUS_OK,
            "error": None,
            "device": device_name,
        }
        try:
            if setup_error is not None:
                raise setup_error
            row["seconds"] = timed_map(job, context, device)
        except Exception as error:  # written down, the program goes on
            row["status"] = STATUS_ERROR
            row["error"] = f"{type(error).__name__}: {error}".replace("\n", " ")
        print(
            f"   {recording.file_id} {map_name} {background or ''}: {row['status']} "
            f"{row['seconds'] if row['seconds'] is not None else row['error']}",
            flush=True,
        )
        rows.append(row)
    return rows
