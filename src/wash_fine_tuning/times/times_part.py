from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import TIME_COLUMNS, TIMED_MAPS, WARM_UP_MAPS
from wash_fine_tuning.maps.recording_context import recording_context
from wash_fine_tuning.output.part_is_finished import part_is_finished
from wash_fine_tuning.output.part_summary import part_summary
from wash_fine_tuning.output.write_csv import write_csv
from wash_fine_tuning.times.time_recording import time_recording
from wash_fine_tuning.times.timed_map import timed_map

ITEM_COLUMNS = ["file_id", "map", "background"]


def times_part(
    recordings: pd.DataFrame,
    model,
    model_name: str,
    audio_dir: str | Path,
    csv_path: str | Path,
    device: str,
    device_name: str,
) -> dict:
    """Part times: two warm-up maps of the first recording that do not count (config.WARM_UP_MAPS),
    then the 9 timed maps of every recording. Only the times are saved, not the maps.

    The part is skipped when its file is finished (all rows there, all ok); otherwise the whole
    part is computed again and the file is replaced. Both cases are printed.

    :param recordings: The recordings (file_id, label).
    :param model: The loaded model.
    :param model_name: "aasist_l".
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param csv_path: The times file (stage_1_paths "times").
    :param device: "cuda" or "cpu".
    :param device_name: GPU name or "cpu" (device_info).
    :returns: part_summary of the part.
    """
    expected = len(recordings) * len(TIMED_MAPS)
    if part_is_finished(csv_path, expected):
        print(f"times: {csv_path} is finished ({expected} rows, all ok), skipped", flush=True)
        return {"part": "times", "ready": expected, "expected": expected, "errors": []}
    if Path(csv_path).is_file():
        print(
            f"times: {csv_path} is not finished (missing or error rows): the whole part is "
            "computed again and the file is replaced",
            flush=True,
        )
    first = recordings.iloc[0]
    try:
        context = recording_context(model, first["file_id"], audio_dir, device, with_noise=True)
        for job in WARM_UP_MAPS:
            seconds = timed_map(job, context, device)
            print(
                f"times: warm-up {job[1]} {job[2] or ''} of {first['file_id']}: {seconds:.3f} s "
                "(not counted)",
                flush=True,
            )
    except Exception as error:  # no times without the warm-up
        message = f"warm-up {first['file_id']}: {type(error).__name__}: {error}"
        print(f"times: error {message}", flush=True)
        return {"part": "times", "ready": 0, "expected": expected, "errors": [message]}
    print(
        f"times: {len(recordings)} recordings x {len(TIMED_MAPS)} maps = {expected} rows",
        flush=True,
    )
    rows = []
    for recording in recordings.itertuples(index=False):
        rows += time_recording(recording, model, model_name, audio_dir, device, device_name)
    write_csv(csv_path, rows, TIME_COLUMNS)
    print(f"times: written {csv_path}", flush=True)
    return part_summary("times", rows, expected, ITEM_COLUMNS)
