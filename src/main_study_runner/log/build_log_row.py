from audio_modifier.config import NONE, NOT_MEASURED
from audio_modifier.report.format_report_value import format_report_value
from main_study_runner.config import LOG_COLUMNS


def build_log_row(values: dict) -> dict[str, str]:
    """Turn the values of one step into a row of the runner log (column -> text).

    None becomes a placeholder, as in the report of audio-modifier: NONE for "error" (no error),
    NOT_MEASURED for any other column (e.g. no number of samples after an error).

    :param values: One value for every column of LOG_COLUMNS.
    :returns: The row, every value as text (floats with full precision).
    :raises ValueError: If values has other keys than LOG_COLUMNS.
    """
    different = sorted(set(values) ^ set(LOG_COLUMNS))
    if different:
        raise ValueError(f"values do not match the log columns: {different}")
    row = {}
    for column in LOG_COLUMNS:
        value = values[column]
        if value is None:
            row[column] = NONE if column == "error" else NOT_MEASURED
        else:
            row[column] = format_report_value(value)
    return row
