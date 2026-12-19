from main_study_scorer.config import LOG_COLUMNS


def build_log_row(values: dict) -> dict[str, str]:
    """One row of a log file, with the columns in the order of LOG_COLUMNS.

    Values are written with str(); None becomes an empty cell.

    :param values: One value for every column of LOG_COLUMNS.
    :returns: Column -> text.
    :raises ValueError: If a column is missing or unknown.
    """
    missing = [column for column in LOG_COLUMNS if column not in values]
    unknown = [column for column in values if column not in LOG_COLUMNS]
    if missing or unknown:
        raise ValueError(f"log row: missing columns {missing}, unknown columns {unknown}")
    return {column: "" if values[column] is None else str(values[column]) for column in LOG_COLUMNS}
