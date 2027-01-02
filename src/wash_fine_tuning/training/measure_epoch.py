import time

import pandas as pd

from wash_fine_tuning.config import (
    DEPENDENCE_COLUMNS,
    DEPENDENCE_NOTE,
    MEASUREMENT_COLUMNS,
    WITH_SILENCE_COLUMNS,
    WITHOUT_SILENCE_COLUMNS,
)
from wash_fine_tuning.training.measure_recordings import measure_recordings
from wash_fine_tuning.training.measurement_rows import measurement_rows
from wash_fine_tuning.training.run_files import append_rows


def measure_epoch(model, epoch: int, data: dict, matrices: dict, paths: dict, device: str) -> dict:
    """The measurement of one epoch: the values of every recording, then the rows, written in
    this order: recordings_with_silence.csv, recordings_without_silence.csv, measurements.csv and
    last dependence.csv (an epoch counts as measured when it is in dependence.csv). The screen
    shows only the values of measurements.csv and one line that dependence.csv is written.

    :param model: AASIST-L with the weights of the epoch.
    :param epoch: The epoch (0 = the weights of the authors).
    :param data: measurement_data (recordings, inputs with and without silence, silent columns).
    :param matrices: grid_matrices of the penalty.
    :param paths: run_paths.
    :param device: "cuda" or "cpu".
    :returns: The row of measurements.csv.
    """
    start = time.perf_counter()
    values = measure_recordings(model, data, matrices, device)
    recordings = data["recordings"]
    with_silence = pd.DataFrame(
        {
            "epoch": epoch,
            "file_id": recordings["file_id"].to_numpy(),
            "label": recordings["label"].to_numpy(),
            "score": values["score_with"],
            "silence_share": values["silence_share"],
            "empty": values["empty"],
            # not written to recordings_with_silence.csv, only used for the row
            "equal_share": data["equal_share"],
        }
    )
    without_silence = pd.DataFrame(
        {
            "epoch": epoch,
            "file_id": recordings["file_id"].to_numpy(),
            "label": recordings["label"].to_numpy(),
            "score": values["score_without"],
        }
    )
    rows = measurement_rows(epoch, with_silence, without_silence)
    rows["measurements"]["seconds"] = round(time.perf_counter() - start, 1)
    append_rows(paths["with_silence"], with_silence.to_dict("records"), WITH_SILENCE_COLUMNS)
    append_rows(
        paths["without_silence"], without_silence.to_dict("records"), WITHOUT_SILENCE_COLUMNS
    )
    append_rows(paths["measurements"], [rows["measurements"]], MEASUREMENT_COLUMNS)
    append_rows(paths["dependence"], [rows["dependence"]], DEPENDENCE_COLUMNS)
    row = rows["measurements"]
    print(
        f"measurement of epoch {epoch} ({row['recordings']} recordings, {row['seconds']:.0f} s): "
        f"EER {row['eer_pct']:.2f} %, score distance {row['score_distance']:.3f}, silence share "
        f"bona fide {row['share_bonafide_pct']:.2f} % (equal share "
        f"{row['equal_share_bonafide_pct']:.2f} %), spoof {row['share_spoof_pct']:.2f} % "
        f"(equal share {row['equal_share_spoof_pct']:.2f} %), "
        f"{row['empty_maps']} maps without importance",
        flush=True,
    )
    print(f"{paths['dependence'].name} written; {DEPENDENCE_NOTE}", flush=True)
    return row
