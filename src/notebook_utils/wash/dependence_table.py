import pandas as pd

from notebook_utils.wash.score_distance import score_distance
from xai_audio_deepfake_shortcuts_audit.evaluation.compute_eer_point import compute_eer_point


def dependence_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of the model with and without silence, per model and mode.

    :param pairs: score_pairs.
    :returns: One row per model and mode, in the order of the pairs: model, mode, recordings,
        eer_with_pct, eer_without_pct (EER in %, compute_eer_point), distance_with,
        distance_without (score_distance), mean_bonafide_with, mean_bonafide_without,
        mean_spoof_with, mean_spoof_without (mean scores).
    """
    rows = []
    for (model, mode), part in pairs.groupby(["model", "mode"], sort=False):
        row = {"model": model, "mode": mode, "recordings": len(part)}
        for when in ("with", "without"):
            scores = part[f"score_{when}"]
            row[f"eer_{when}_pct"] = 100 * compute_eer_point(scores, part["label"])["eer"]
            row[f"distance_{when}"] = score_distance(scores, part["label"])
        for label in ("bonafide", "spoof"):
            for when in ("with", "without"):
                row[f"mean_{label}_{when}"] = part.loc[
                    part["label"] == label, f"score_{when}"
                ].mean()
        rows.append(row)
    return pd.DataFrame(rows)
