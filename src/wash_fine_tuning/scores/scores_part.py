from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import MODES, SCORE_COLUMNS, VERSIONS
from wash_fine_tuning.output.part_is_finished import part_is_finished
from wash_fine_tuning.output.part_summary import part_summary
from wash_fine_tuning.output.write_csv import write_csv
from wash_fine_tuning.scores.score_recordings import score_recordings

ITEM_COLUMNS = ["version", "mode", "dataset", "file_id"]


def scores_part(
    model,
    model_name: str,
    recordings: pd.DataFrame,
    audio_dir: str | Path,
    csv_path: str | Path,
    device: str,
) -> dict:
    """Part scores: skipped when its file is finished (all rows there, all ok); otherwise the
    whole part is computed again and the file is replaced. Both cases are printed.

    :param model: The loaded model.
    :param model_name: config.MODEL_NAME.
    :param recordings: The recordings of the list (dataset, file_id, label).
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param csv_path: The score file (result_paths "scores").
    :param device: "cuda" or "cpu".
    :returns: part_summary of the part.
    """
    expected = len(recordings) * len(VERSIONS) * len(MODES)
    if part_is_finished(csv_path, expected):
        print(f"scores: {csv_path} is finished ({expected} rows, all ok), skipped", flush=True)
        return {"part": "scores", "ready": expected, "expected": expected, "errors": []}
    if Path(csv_path).is_file():
        print(
            f"scores: {csv_path} is not finished (missing or error rows): the whole part is "
            "computed again and the file is replaced",
            flush=True,
        )
    print(
        f"scores: {len(recordings)} recordings x {len(VERSIONS)} versions x {len(MODES)} "
        f"modes = {expected} rows",
        flush=True,
    )
    rows = score_recordings(model, model_name, recordings, audio_dir, device)
    write_csv(csv_path, rows, SCORE_COLUMNS)
    print(f"scores: written {csv_path}", flush=True)
    return part_summary("scores", rows, expected, ITEM_COLUMNS)
