import csv
from pathlib import Path

from wash_fine_tuning.config import STATUS_OK


def part_is_finished(path: str | Path, expected_rows: int) -> bool:
    """Is the file of a part (scores, times) finished: expected_rows rows, all with status ok?

    A file with an error row or with another number of rows is not finished, so the same command
    computes the whole part again and replaces the file.

    :param path: The CSV file of the part.
    :param expected_rows: Number of rows of a finished file.
    :returns: True if the file exists with expected_rows rows, all ok.
    """
    path = Path(path)
    if not path.is_file():
        return False
    with open(path, encoding="utf-8", newline="") as file:
        statuses = [row.get("status") for row in csv.DictReader(file)]
    return len(statuses) == expected_rows and all(status == STATUS_OK for status in statuses)
