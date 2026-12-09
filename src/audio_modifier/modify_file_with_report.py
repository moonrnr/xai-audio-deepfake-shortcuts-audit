from datetime import datetime, timezone
from pathlib import Path

from audio_modifier import __version__
from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.audio_io.get_ffmpeg_version import get_ffmpeg_version
from audio_modifier.audio_io.read_header import read_header
from audio_modifier.audio_io.resolve_output_format import resolve_output_format
from audio_modifier.checks.check_input import check_input
from audio_modifier.checks.normalize_params import normalize_params
from audio_modifier.config import CHANNELS, PARAMETER_COLUMNS, REPORT_COLUMNS, SAMPLE_RATE_HZ
from audio_modifier.modify_file import modify_file
from audio_modifier.report.append_report_row import append_report_row
from audio_modifier.report.build_report_row import build_report_row
from audio_modifier.report.check_report_header import check_report_header
from audio_modifier.report.measure_features import measure_features

# errors of a run that are written to the report as an error row (the same as in cli.py)
EXPECTED_ERRORS = (OSError, ValueError, RuntimeError)


def modify_file_with_report(
    input_path: str | Path,
    output_path: str | Path,
    modification: str,
    report_path: str | Path,
    params: dict | None = None,
    output_format: str = "original",
    overwrite: bool = False,
) -> dict[str, str]:
    """Run modify_file, measure the features before and after and append one row to a CSV
    report, also when the run ends with an expected error (status "error", no audio file).

    The _before features are measured on the decoded input whenever the input passed its
    checks and could be decoded; the _after features on the output file decoded again. The
    report is locked while it is written, so several processes may append to it at the same
    time (POSIX only, not Windows).

    No audio file is left without an "ok" row: after the output file was written, any failure
    (an expected or unexpected exception during the measurement, an interruption such as
    KeyboardInterrupt, a failed report write) removes it. Expected errors become an error row;
    any other exception is re-raised without a row.

    :param input_path: Path of the input audio file.
    :param output_path: Path of the output file.
    :param modification: A key of MODIFICATIONS in modify_file.py, e.g. "identity".
    :param report_path: Path of the CSV report (.csv); created with the header if missing.
    :param params: Keyword arguments of the modification, named after PARAMETER_COLUMNS in
        config.py, e.g. {"gain_db": -6.0}; None for no arguments. They are checked and
        completed by normalize_params (defaults filled in, numbers converted to float), so
        the report shows the values used and writes -6.0 also for -6.
    :param output_format: original, flac16, flac24 or wav-float.
    :param overwrite: Replace output_path if it already exists.
    :returns: The report row (column -> text); row["status"] is "ok" or "error";
        row["warnings"] holds the warnings joined with "; " (or NONE).
    :raises ValueError: If report_path does not end with .csv, the report has a different
        header or params has an unknown name, a name that does not belong to the
        modification, misses a required one or has a value that is not a finite number; then
        nothing is processed and no row is written. Also if the header changes while the run
        is processed.
    :raises OSError: If the report cannot be read or written.
    """
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    check_report_header(report_path, REPORT_COLUMNS)
    unknown = sorted(set(params or {}) - set(PARAMETER_COLUMNS))
    if unknown:
        raise ValueError(f"unknown parameters {unknown}, expected names from {PARAMETER_COLUMNS}")
    params = normalize_params(modification, params)

    input_path = Path(input_path)
    output_path = Path(output_path)
    files = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "modification": modification,
        "output_format_requested": output_format,
    }
    features_before = None
    features_after = None
    error = None
    warnings = []

    # input: the same checks as modify_file, only to measure the features before; an error
    # here is raised again by modify_file below with the same message
    waveform = None
    try:
        header = read_header(input_path)
        files.update(
            input_format=header["format"],
            input_subtype=header["subtype"],
            sample_rate_hz=header["sample_rate_hz"],
        )
        check_input(header, SAMPLE_RATE_HZ, CHANNELS)
        waveform = decode_audio(input_path)
        codec = (params or {}).get("codec") if modification == "codec" else None
        files["output_format"] = resolve_output_format(header, output_format, output_path, codec)
    except EXPECTED_ERRORS:
        pass

    # written: the output file exists; keep_output: its "ok" row is in the report
    written = False
    keep_output = False
    try:
        try:
            if waveform is not None:
                features_before = measure_features(waveform, files["sample_rate_hz"], input_path)
            result = modify_file(
                input_path, output_path, modification, params, output_format, overwrite
            )
            written = True
            warnings = result["warnings"]
            output_waveform = decode_audio(output_path)
            features_after = measure_features(
                output_waveform, result["sample_rate_hz"], output_path
            )
        except EXPECTED_ERRORS as exception:
            error = " ".join(str(exception).split()) or type(exception).__name__
            features_after = None

        try:
            ffmpeg_version = get_ffmpeg_version()
        except EXPECTED_ERRORS:
            ffmpeg_version = None
        run = {
            "timestamp_utc": timestamp,
            "program_version": __version__,
            "ffmpeg_version": ffmpeg_version,
            "status": "ok" if error is None else "error",
            "error": error,
            "warnings": "; ".join(warnings) or None,
        }
        row = build_report_row(run, files, params, features_before, features_after)
        append_report_row(report_path, row, REPORT_COLUMNS)
        keep_output = error is None
    finally:
        # runs for every outcome, also for an unexpected exception or KeyboardInterrupt
        if written and not keep_output:
            output_path.unlink(missing_ok=True)
    return row
