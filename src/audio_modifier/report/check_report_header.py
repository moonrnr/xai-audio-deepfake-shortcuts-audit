import csv
import fcntl
from pathlib import Path


def check_report_header(report_path: str | Path, columns: list[str]) -> None:
    """Check that a report can be appended to: it ends with .csv and is missing, empty or has
    exactly the expected header. The file is locked (fcntl.flock, exclusive) while it is read;
    POSIX only (Linux, macOS), Windows is not supported.

    :param report_path: Path of the CSV report.
    :param columns: Expected columns, e.g. REPORT_COLUMNS from config.py.
    :raises ValueError: If the path does not end with .csv or the header is different.
    """
    report_path = Path(report_path)
    if report_path.suffix.lower() != ".csv":
        raise ValueError(f"report file must end with .csv: {report_path}")
    if not report_path.exists():
        return

    with open(report_path, encoding="utf-8", newline="") as file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX)
        header = next(csv.reader(file), None)
    if header is not None and header != columns:
        raise ValueError(
            f"report {report_path} has a different header (another version of audio-modifier?); "
            "use a new report file"
        )
