from pathlib import Path


def is_done(path: str | Path, ok_paths: set[str]) -> bool:
    """Whether a step is done: its file exists and has an "ok" row.

    A file is written under a temporary name and renamed only when it is complete
    (encode_audio), so an existing file is never half-written; a file without an "ok" row (the
    process was killed between the rename and the row) is not done and is written again.

    :param path: Path of the output file, as written in the report or the log.
    :param ok_paths: Output paths with an "ok" row (read_ok_paths).
    :returns: True if both are true.
    """
    return str(path) in ok_paths and Path(path).is_file()
