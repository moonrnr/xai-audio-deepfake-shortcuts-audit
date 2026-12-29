import time
from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import STATUS_ERROR
from wash_fine_tuning.maps.map_recording import map_recording
from wash_fine_tuning.output.part_summary import part_summary


def maps_part(
    recordings: pd.DataFrame,
    jobs: list[tuple],
    model,
    model_name: str,
    paths: dict,
    audio_dir: str | Path,
    device: str,
    run_info: dict,
) -> dict:
    """Part maps: every map of every recording (map_recording); maps that exist are skipped, so
    the same command continues an interrupted run. After every recording one short line: its
    number, the new maps, its errors (with their messages) and its seconds.

    :param recordings: The recordings (dataset, file_id, label).
    :param jobs: (method, map name, background) of every map of a recording (config.MAP_JOBS).
    :param model: The loaded model.
    :param model_name: config.MODEL_NAME.
    :param paths: result_paths of the model.
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param device: "cuda" or "cpu".
    :param run_info: Values of the log rows (map_recording).
    :returns: part_summary of the part (ready = maps that are there).
    """
    print(f"maps: {len(recordings)} recordings x {len(jobs)} maps", flush=True)
    rows = []
    for number, recording in enumerate(recordings.itertuples(index=False), start=1):
        start = time.perf_counter()
        results = [
            map_recording(job, recording, model, model_name, paths, audio_dir, device, run_info)
            for job in jobs
        ]
        errors = [result for result in results if result["status"] == STATUS_ERROR]
        for error in errors:
            print(
                f"  error: {recording.file_id} {error['map']} {error['background']}: "
                f"{error['error']}",
                flush=True,
            )
        print(
            f"{number}/{len(recordings)} {recording.file_id} ({recording.dataset}): "
            f"{sum(result['new'] for result in results)} new maps, {len(errors)} errors, "
            f"{time.perf_counter() - start:.1f} s",
            flush=True,
        )
        rows += results
    return part_summary("maps", rows, len(recordings) * len(jobs), ["file_id", "map", "background"])
