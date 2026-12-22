import csv
from pathlib import Path


def check_csv_header(csv_path: str | Path, columns: list[str]) -> None:
    """Check that an existing CSV file has exactly the expected header, so rows of two formats
    (e.g. a score file of main_study_scorer 0.1.0) are never mixed in one file.

    :param csv_path: Path of the score or log file; a missing or empty file is fine (it gets
        the header with its first row).
    :param columns: The expected columns, in their order.
    :raises ValueError: If the file exists with another header.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return
    with open(csv_path, encoding="utf-8", newline="") as file:
        header = next(csv.reader(file), [])
    if header != columns:
        raise ValueError(
            f"{csv_path} has another header (another format, e.g. of an older version of the "
            f"scorer): {header}; expected {columns}. Move the file away or use another "
            "--scores-dir"
        )
