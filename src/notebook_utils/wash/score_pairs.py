import numpy as np
import pandas as pd

DIRECTIONS = {
    ("bonafide", "spoof"): "bona fide -> spoof",
    ("spoof", "bonafide"): "spoof -> bona fide",
}


def score_pairs(scores: pd.DataFrame) -> pd.DataFrame:
    """Every recording with silence (identity) next to the same recording without silence
    (trim_both), with the decisions of the model.

    Decision: bona fide when the score is above 0, otherwise spoof.

    :param scores: Score rows (columns model, mode, version, file_id, label, score).
    :returns: One row per model, mode and recording (models and modes in the order of the rows,
        the recordings in their order inside): model, mode, file_id, label, score_with,
        score_without, decision_with, decision_without, changed (True / False) and direction
        ("bona fide -> spoof", "spoof -> bona fide" or "no change").
    """
    key = ["model", "mode", "file_id", "label"]
    with_silence = scores[scores["version"] == "identity"][[*key, "score"]]
    without = scores[scores["version"] == "trim_both"][[*key, "score"]]
    pairs = with_silence.merge(without, on=key, suffixes=("_with", "_without"), validate="1:1")
    for when in ("with", "without"):
        pairs[f"decision_{when}"] = np.where(pairs[f"score_{when}"] > 0, "bonafide", "spoof")
    pairs["changed"] = pairs["decision_with"] != pairs["decision_without"]
    pairs["direction"] = [
        DIRECTIONS.get(pair, "no change")
        for pair in zip(pairs["decision_with"], pairs["decision_without"], strict=True)
    ]
    # models and modes in the order they first appear, the recordings in their order inside
    order = {
        name: {v: k for k, v in enumerate(dict.fromkeys(pairs[name]))} for name in ("model", "mode")
    }
    pairs = pairs.sort_values(["model", "mode"], key=lambda c: c.map(order[c.name]), kind="stable")
    return pairs.reset_index(drop=True)
