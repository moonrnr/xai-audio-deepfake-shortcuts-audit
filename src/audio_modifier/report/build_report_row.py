from audio_modifier.config import (
    FEATURE_NAMES,
    FILE_COLUMNS,
    NO_CHANGE,
    NONE,
    NOT_MEASURED,
    PARAMETER_COLUMNS,
    REPORT_COLUMNS,
    RUN_COLUMNS,
)
from audio_modifier.report.format_report_value import format_report_value


def build_report_row(
    run: dict,
    files: dict,
    params: dict,
    features_before: dict | None,
    features_after: dict | None,
) -> dict[str, str]:
    """Build one report row with a text value for every column of REPORT_COLUMNS, in its order;
    no cell is empty: unused parameters are NO_CHANGE, a missing error or warning is NONE and a
    value that could not be measured is NOT_MEASURED.

    :param run: Values of RUN_COLUMNS; None for error or warnings means NONE (no error, no
        warning), None for another column means NOT_MEASURED.
    :param files: Values of FILE_COLUMNS; a missing key or None means NOT_MEASURED.
    :param params: Parameters of the modification; keys are names of PARAMETER_COLUMNS.
    :param features_before: Result of measure_features for the input; None if not measured.
    :param features_after: Result of measure_features for the output; None if not measured.
    :returns: Dictionary column -> text, with the keys of REPORT_COLUMNS in their order.
    :raises ValueError: If params has a key that is not a parameter column, or run misses a
        column.
    """
    unknown = sorted(set(params) - set(PARAMETER_COLUMNS))
    if unknown:
        raise ValueError(f"unknown parameters {unknown}, expected names from {PARAMETER_COLUMNS}")
    missing = [column for column in RUN_COLUMNS if column not in run]
    if missing:
        raise ValueError(f"missing run values: {missing}")

    row = {}
    for column in RUN_COLUMNS:
        value = run[column]
        if value is None:
            value = NONE if column in ("error", "warnings") else NOT_MEASURED
        row[column] = value
    for column in FILE_COLUMNS:
        value = files.get(column)
        row[column] = NOT_MEASURED if value is None else value
    for column in PARAMETER_COLUMNS:
        row[column] = params.get(column, NO_CHANGE)
    for name in FEATURE_NAMES:
        for when, features in [("before", features_before), ("after", features_after)]:
            row[f"{name}_{when}"] = NOT_MEASURED if features is None else features[name]

    return {column: format_report_value(row[column]) for column in REPORT_COLUMNS}
