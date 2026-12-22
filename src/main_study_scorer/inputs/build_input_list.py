from pathlib import Path

import pandas as pd

from main_study_runner.config import RUNS
from main_study_runner.paths.decoded_path import decoded_path


def build_input_list(
    report_path: str | Path, recordings: pd.DataFrame, dataset: str
) -> pd.DataFrame:
    """Files of one dataset that a model scores: every "ok" row of the runner report, with the
    path of the WAV file the model gets and the label of the recording.

    For a codec run the report has the .mp3 / .m4a file; the model gets the WAV float file
    decoded from it (decoded_path), next to it.

    :param report_path: Report of audio-modifier of the dataset (main_study_runner output).
    :param recordings: List of recordings of notebook 12a (read_recordings).
    :param dataset: Name of the dataset.
    :returns: Columns dataset, run, file_id, label, path (repo path as in the report, posix),
        ordered by the runs of RUNS (identity first) and then by the list of recordings.
    :raises FileNotFoundError: If the report does not exist.
    :raises ValueError: If a run is unknown, a run and file appear twice or a file has no
        label in the list of recordings.
    """
    report_path = Path(report_path)
    if not report_path.is_file():
        raise FileNotFoundError(f"report not found: {report_path}")
    report = pd.read_csv(report_path, dtype=str, keep_default_na=False)
    rows = report.loc[report["status"] == "ok", ["output_path"]].copy()
    rows["run"] = [Path(path).parent.name for path in rows["output_path"]]
    rows["file_id"] = [Path(path).stem for path in rows["output_path"]]

    unknown = sorted(set(rows["run"]) - set(RUNS))
    if unknown:
        raise ValueError(f"{report_path}: unknown runs {unknown}")
    repeated = rows.duplicated(["run", "file_id"])
    if repeated.any():
        first = rows[repeated].iloc[0]
        raise ValueError(f"{report_path}: two ok rows for {first['run']}/{first['file_id']}")
    rows["path"] = [
        decoded_path(path).as_posix()
        if RUNS[run]["modification"] == "codec"
        else Path(path).as_posix()
        for path, run in zip(rows["output_path"], rows["run"], strict=True)
    ]

    labels = recordings.loc[recordings["dataset"] == dataset, ["file_id", "label"]]
    labels = labels.reset_index(drop=True).rename_axis("list_position").reset_index()
    rows = rows.merge(labels, on="file_id", how="left", validate="many_to_one")
    if rows["label"].isna().any():
        missing = rows.loc[rows["label"].isna(), "file_id"].iloc[0]
        raise ValueError(f"{report_path}: file {missing} is not in the list of recordings")

    rows["run_position"] = [list(RUNS).index(run) for run in rows["run"]]
    rows = rows.sort_values(["run_position", "list_position"], kind="stable")
    rows.insert(0, "dataset", dataset)
    return rows[["dataset", "run", "file_id", "label", "path"]].reset_index(drop=True)
