from pathlib import Path

from audio_modifier import __version__ as audio_modifier_version
from audio_modifier.audio_io.get_ffmpeg_version import get_ffmpeg_version
from audio_modifier.modify_file_with_report import EXPECTED_ERRORS
from audio_modifier.report.append_report_row import append_report_row
from main_study_runner import __version__ as runner_version
from main_study_runner.config import LOG_COLUMNS
from main_study_runner.log.build_log_row import build_log_row


def append_log_row(log_path: str | Path, values: dict) -> dict[str, str]:
    """Add the versions to the values of one step and append them as one row to the runner log.

    The row is written by append_report_row of audio-modifier: the log is locked while it is
    written, so the five datasets may run at the same time, and the header is written first if
    the log is new.

    :param log_path: Path of the runner log of the dataset.
    :param values: One value for every column of LOG_COLUMNS except runner_version,
        audio_modifier_version and ffmpeg_version.
    :returns: The written row.
    :raises ValueError: If a column is missing or the log has another header.
    """
    try:
        ffmpeg_version = get_ffmpeg_version()
    except EXPECTED_ERRORS:
        ffmpeg_version = None
    versions = {
        "runner_version": runner_version,
        "audio_modifier_version": audio_modifier_version,
        "ffmpeg_version": ffmpeg_version,
    }
    row = build_log_row({**values, **versions})
    append_report_row(log_path, row, LOG_COLUMNS)
    return row
