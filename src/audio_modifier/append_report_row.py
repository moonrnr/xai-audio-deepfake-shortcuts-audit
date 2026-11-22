import csv
import fcntl
import io
import os
from pathlib import Path


def append_report_row(report_path: str | Path, row: dict[str, str], columns: list[str]) -> Path:
    """Append one row to a CSV report; write the header first if the file is missing or empty.

    Several processes may append to the same report at the same time: the file is locked
    (fcntl.flock, exclusive) while its header is checked and the row is written, the row is
    written with one write call, then flushed to disk. POSIX only (Linux, macOS), Windows is
    not supported.

    :param report_path: Path of the CSV report; missing parent folders are created.
    :param row: One value (text) for every column.
    :param columns: Columns in their order, e.g. REPORT_COLUMNS from config.py.
    :returns: Path of the report.
    :raises ValueError: If the row has other keys than columns, a value is empty, or the
        report has a different header.
    """
    different = sorted(set(row) ^ set(columns))
    if different:
        raise ValueError(f"row keys do not match the report columns: {different}")
    empty = [column for column in columns if row[column] == ""]
    if empty:
        raise ValueError(f"empty report values: {empty}")

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "a+", encoding="utf-8", newline="") as file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX)
        file.seek(0)
        header = next(csv.reader(file), None)
        if header is not None and header != columns:
            raise ValueError(f"report {report_path} has a different header; use a new report file")

        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        if header is None:
            writer.writerow(columns)
        writer.writerow([row[column] for column in columns])
        file.write(text.getvalue())
        file.flush()
        os.fsync(file.fileno())
    return report_path
