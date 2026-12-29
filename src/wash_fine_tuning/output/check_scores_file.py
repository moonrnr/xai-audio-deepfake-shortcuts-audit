from pathlib import Path

import pandas as pd

from main_study_scorer.output.check_csv_header import check_csv_header
from wash_fine_tuning.config import SCORE_COLUMNS


def check_scores_file(path: str | Path, recordings: pd.DataFrame) -> None:
    """Protects an existing score file: the part scores replaces the whole file, so it must not
    hold recordings of another list.

    :param path: The score file (<model>_scores.csv); a missing file is fine.
    :param recordings: The recordings of the command (dataset, file_id).
    :raises ValueError: If the file has another header (another format, e.g. of version 0.1.0)
        or recordings that are not in the list.
    """
    path = Path(path)
    if not path.is_file():
        return
    check_csv_header(path, SCORE_COLUMNS)
    old = pd.read_csv(path, dtype={"file_id": str}, usecols=["dataset", "file_id"])
    listed = set(zip(recordings["dataset"], recordings["file_id"], strict=True))
    other = sorted(set(zip(old["dataset"], old["file_id"], strict=True)) - listed)
    if other:
        raise ValueError(
            f"{path} has {len(other)} recordings that are not in the list (e.g. "
            f"{other[0][0]} {other[0][1]}); nothing was changed. Use another --output-dir"
        )
