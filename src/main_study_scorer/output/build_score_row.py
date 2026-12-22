from main_study_scorer.config import SCORE_COLUMNS, SCORE_STATUSES


def build_score_row(values: dict) -> dict[str, str]:
    """One row of a score file, with the columns in the order of SCORE_COLUMNS.

    Numbers are written with str(), so a score keeps all its digits (no rounding); None becomes
    an empty cell (e.g. the scores of an error row).

    :param values: One value for every column of SCORE_COLUMNS.
    :returns: Column -> text.
    :raises ValueError: If a column is missing or unknown, or the status is not in
        SCORE_STATUSES.
    """
    missing = [column for column in SCORE_COLUMNS if column not in values]
    unknown = [column for column in values if column not in SCORE_COLUMNS]
    if missing or unknown:
        raise ValueError(f"score row: missing columns {missing}, unknown columns {unknown}")
    if values["status"] not in SCORE_STATUSES:
        raise ValueError(f"score row: status must be one of {SCORE_STATUSES}")
    return {
        column: "" if values[column] is None else str(values[column]) for column in SCORE_COLUMNS
    }
