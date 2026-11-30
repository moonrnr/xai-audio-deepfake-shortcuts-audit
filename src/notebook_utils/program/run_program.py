from pathlib import Path

import pandas as pd

from audio_modifier.config import OUTPUT_FORMATS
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

    The output format is "original", or "flac24" for MP3 input, so the output stays lossless
    ("original" would write MP3 again); with --codec the output is the codec file itself
    (.mp3 / .m4a, format "original"). An existing output file is replaced, so a notebook can be
    run again.

    :param recording: One row of the metadata (file_id, path relative to repo_root).
    :param modification: identity, gain, trim, lowpass, resample or codec.
    :param params: Parameters of the modification, e.g. {"gain_db": -6.0}.
    :param repo_root: Folder of the project; the metadata paths are relative to it.
    :param output_dir: Folder for the output file.
    :param report_path: CSV report the row is appended to.
    :returns: The report row, plus input_path and output_path as Path objects.
    """
    input_path = repo_root / recording["path"]
    lossy = input_path.suffix.lower() == ".mp3"  # keep the output lossless (flac24)
    suffix = ".flac" if lossy else input_path.suffix
    output_format = "flac24" if lossy else "original"
    if modification == "codec":
        suffix = OUTPUT_FORMATS[params["codec"]]["extension"]
        output_format = "original"
    label = "_".join([modification, *(str(value) for value in (params or {}).values())])
    output_path = output_dir / f"{recording['file_id']}_{label}{suffix}"
    row = modify_file_with_report(
        input_path,
        output_path,
        modification,
        report_path,
        params,
        output_format=output_format,
        overwrite=True,
    )
    return {**row, "input_path": input_path, "output_path": output_path}
