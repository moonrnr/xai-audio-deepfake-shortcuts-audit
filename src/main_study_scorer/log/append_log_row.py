import csv
from pathlib import Path

from main_study_scorer.config import LOG_COLUMNS
from main_study_scorer.output.check_csv_header import check_csv_header


def append_log_row(csv_path: str | Path, row: dict[str, str]) -> None:
    """Append one row to a log file at once; write the header first if the file is new.

    :param csv_path: Path of the log file (log_csv_path); its folder is created if needed.
    :param row: Row of build_log_row.
    :raises ValueError: If the file exists with another header.
    """
    csv_path = Path(csv_path)
    check_csv_header(csv_path, LOG_COLUMNS)
    is_new = not csv_path.is_file() or csv_path.stat().st_size == 0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
