from pathlib import Path

import pandas as pd

from main_study_explainer.scores.explained_from_scorer import explained_from_scorer
from main_study_scorer.output.score_csv_path import score_csv_path


def scorer_score(
    scores_dir: str | Path,
    model_name: str,
    dataset: str,
    mode: str,
    file_id: str,
    run: str = "identity",
) -> float | None:
    """Explained score of one recording from the scorer's results (one run, default identity).

    :param scores_dir: Folder of the scorer's score files (--scores-dir).
    :param model_name: Key of config.MODELS.
    :param dataset: Dataset of the recording.
    :param mode: "original" or "full".
    :param file_id: File id as text.
    :param run: Run of the modification study (--variant of the explainer).
    :returns: The explained score, or None (with a warning) if the file or the row is missing.
    """
    path = score_csv_path(scores_dir, model_name, dataset)
    if not path.is_file():
        print(f"WARNING: no scorer results {path}", flush=True)
        return None
    scores = pd.read_csv(path, dtype={"file_id": str})
    row = scores[
        (scores["run"] == run)
        & (scores["mode"] == mode)
        & (scores["file_id"] == file_id)
        & (scores["status"] == "ok")
    ]
    if row.empty:
        print(f"WARNING: no {run} row of {file_id} ({mode}) in {path}", flush=True)
        return None
    return explained_from_scorer(row["score_bonafide"].iloc[0], row["score_spoof"].iloc[0])
