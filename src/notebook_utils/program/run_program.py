from pathlib import Path

import pandas as pd

from audio_modifier.modify_file_with_report import modify_file_with_report


def run_program(
    recording: pd.Series,
    modification: str,
    params: dict | None = None,
    *,
    repo_root: Path,
    output_dir: Path,
    report_path: Path,
) -> dict:
    """Run audio-modifier on one recording and append a row to a report.

    The output format is "original", or "flac24" for MP3 input ("original" does not support
    lossy input yet); an existing output file is replaced, so a notebook can be run again.

    :param recording: One row of the metadata (file_id, path relative to repo_root).
    :param modification: identity, gain, trim or lowpass.
    :param params: Parameters of the modification, e.g. {"gain_db": -6.0}.
    :param repo_root: Folder of the project; the metadata paths are relative to it.
    :param output_dir: Folder for the output file.
    :param report_path: CSV report the row is appended to.
    :returns: The report row, plus input_path and output_path as Path objects.
    """
    input_path = repo_root / recording["path"]
    lossy = input_path.suffix.lower() == ".mp3"  # "original" does not support lossy input yet
    suffix = ".flac" if lossy else input_path.suffix
    label = "_".join([modification, *(str(value) for value in (params or {}).values())])
    output_path = output_dir / f"{recording['file_id']}_{label}{suffix}"
    row = modify_file_with_report(
        input_path,
        output_path,
        modification,
        report_path,
        params,
        output_format="flac24" if lossy else "original",
        overwrite=True,
    )
    return {**row, "input_path": input_path, "output_path": output_path}
