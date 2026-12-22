import csv
from pathlib import Path


def read_ok_paths(
    csv_path: str | Path, version_column: str, version: str, step: str | None = None
) -> set[str]:
    """Output paths that have an "ok" row in a report of audio-modifier or in a runner log.

    Only rows written with the given version count, so a file of another version is written
    again.

    :param csv_path: Path of the report or of the log; a missing file gives an empty set.
    :param version_column: Column with the version, e.g. "program_version" (report) or
        "audio_modifier_version" (log).
    :param version: Version a row must have, e.g. "1.0.0".
    :param step: For the log: only rows of this step ("modify" or "decode"); None for the
        report (no step column).
    :returns: Values of the column output_path of these rows.
    :raises ValueError: If a needed column is missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return set()
    with open(csv_path, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        needed = ["status", "output_path", version_column] + ([] if step is None else ["step"])
        missing = [column for column in needed if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{csv_path}: missing columns {missing}")
        return {
            row["output_path"]
            for row in reader
            if row["status"] == "ok"
            and row[version_column] == version
            and (step is None or row["step"] == step)
        }
