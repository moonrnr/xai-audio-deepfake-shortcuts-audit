import csv
from pathlib import Path


def write_csv(path: str | Path, rows: list[dict], columns: list[str]) -> None:
    """Write all rows of a part into one CSV file; an existing file is replaced.

    The file is written under a temporary name and then renamed, so the file is always complete.
    Values are written with str() (no rounding); None becomes an empty cell.

    :param path: Path of the CSV file; its folder is created if needed.
    :param rows: One dict per row with the keys of columns.
    :param columns: The columns in their order.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {column: "" if row[column] is None else row[column] for column in columns}
            )
    temporary.replace(path)
