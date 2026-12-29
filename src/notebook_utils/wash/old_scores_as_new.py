from pathlib import Path

import pandas as pd


def old_scores_as_new(path: str | Path, model: str = "aasist") -> pd.DataFrame:
    """The score file of the main study in the columns of the score file of wash_fine_tuning.

    Only the runs identity (with silence) and trim_both (without silence) are kept; the run
    becomes the column version and score = score_bonafide - score_spoof.

    :param path: Score file of main_study_scorer, e.g. 01_aasist/aasist_01_asvspoof_2019.csv.
    :param model: Name written into the column model.
    :returns: Columns model, mode, version, file_id, label, num_samples, score_bonafide,
        score_spoof, score, status, error.
    """
    old = pd.read_csv(path, dtype={"file_id": str}, float_precision="round_trip")
    old = old[old["run"].isin(["identity", "trim_both"])].rename(columns={"run": "version"})
    old = old.assign(model=model, score=old["score_bonafide"] - old["score_spoof"])
    columns = [
        "model",
        "mode",
        "version",
        "file_id",
        "label",
        "num_samples",
        "score_bonafide",
        "score_spoof",
        "score",
        "status",
        "error",
    ]
    return old[columns].reset_index(drop=True)
