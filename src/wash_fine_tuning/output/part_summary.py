from wash_fine_tuning.config import STATUS_ERROR, STATUS_OK


def part_summary(part: str, rows: list[dict], expected: int, item_columns: list[str]) -> dict:
    """Summary of a part from its rows: how many are ready (status ok) and the error messages.

    :param part: "scores", "maps" or "times".
    :param rows: Rows of the part with "status" and "error".
    :param expected: Number of rows (or maps) of a finished part.
    :param item_columns: Columns that name a row in an error line, e.g. ["version", "mode",
        "file_id"].
    :returns: {"part", "ready", "expected", "errors": ["<item>: <message>", ...]}.
    """
    errors = []
    for row in rows:
        if row["status"] == STATUS_ERROR:
            item = " ".join(str(row[column]) for column in item_columns if row.get(column))
            errors.append(f"{item}: {row['error']}")
    ready = sum(row["status"] == STATUS_OK for row in rows)
    return {"part": part, "ready": ready, "expected": expected, "errors": errors}
