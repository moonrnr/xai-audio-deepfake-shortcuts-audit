import csv
from pathlib import Path


def read_done_keys(csv_path: str | Path) -> set[tuple[str, str, str]]:
    """Files that already have a score: (model, mode, path) of every "ok" row of a score file.

    Error rows do not count, so the same command scores these files again.

    :param csv_path: Path of the score file; a missing file gives an empty set.
    :returns: Set of (model, mode, path).
    :raises ValueError: If a needed column is missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return set()
    with open(csv_path, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        needed = ["model", "mode", "path", "status"]
        missing = [column for column in needed if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{csv_path}: missing columns {missing}")
        return {(row["model"], row["mode"], row["path"]) for row in reader if row["status"] == "ok"}
