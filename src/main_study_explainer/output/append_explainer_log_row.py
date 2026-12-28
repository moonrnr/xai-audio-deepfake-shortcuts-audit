import csv
from pathlib import Path

from main_study_explainer.config import LOG_COLUMNS
from main_study_scorer.output.check_csv_header import check_csv_header


def append_explainer_log_row(path: str | Path, row: dict) -> None:
    """Append one row (one map) to the log; write the header first if the file is new.

    :param path: Path of the log file; its folder is created if needed.
    :param row: Values of config.LOG_COLUMNS (missing ones stay empty).
    :raises ValueError: If the file exists with another header.
    """
    path = Path(path)
    check_csv_header(path, LOG_COLUMNS)
    is_new = not path.is_file() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_COLUMNS, restval="")
        if is_new:
            writer.writeheader()
        writer.writerow(row)
