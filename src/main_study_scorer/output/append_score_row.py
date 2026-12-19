import csv
from pathlib import Path

from main_study_scorer.config import SCORE_COLUMNS
from main_study_scorer.output.check_csv_header import check_csv_header


def append_score_row(csv_path: str | Path, row: dict[str, str]) -> None:
    """Append one row to a score file at once; write the header first if the file is new.

    The file is opened and closed for every row, so a row is on disk as soon as it is written
    and an interrupted run loses no score.

    :param csv_path: Path of the score file; its folder is created if needed.
    :param row: Row of build_score_row.
    :raises ValueError: If the file exists with another header.
    """
    csv_path = Path(csv_path)
    check_csv_header(csv_path, SCORE_COLUMNS)
    is_new = not csv_path.is_file() or csv_path.stat().st_size == 0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SCORE_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
