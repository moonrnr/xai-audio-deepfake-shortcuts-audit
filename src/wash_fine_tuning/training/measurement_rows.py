import pandas as pd

from notebook_utils.wash.changed_table import changed_table
from notebook_utils.wash.score_distance import score_distance
from notebook_utils.wash.score_pairs import score_pairs
from wash_fine_tuning.config import MAP_MODE, MODEL_NAME
from xai_audio_deepfake_shortcuts_audit.evaluation.compute_eer_point import compute_eer_point


def measurement_rows(epoch: int, with_silence: pd.DataFrame, without_silence: pd.DataFrame) -> dict:
    """The rows of one measurement (plan, section 8.2), from the values of every recording.

    - measurements.csv (shown): EER with silence (compute_eer_point), score distance
      (score_distance), mean silence share of bona fide and of spoof (maps without importance
      left out), mean equal share of bona fide and of spoof (all recordings; the same for every
      epoch), number of maps without importance;
    - dependence.csv (hidden until the choice of the penalty strength): EER without silence and
      the changed decisions of bona fide and of spoof (score_pairs, changed_table: bona fide
      above 0), as in notebooks 19b-19d.

    :param epoch: The epoch (0 = before the training).
    :param with_silence: One row per recording: file_id, label, score, silence_share (0-1), empty,
        equal_share (0-1).
    :param without_silence: One row per recording: file_id, label, score.
    :returns: {"measurements": row, "dependence": row} (shares and EER in %).
    """
    labels, scores = with_silence["label"], with_silence["score"]
    empty = with_silence["empty"].astype(bool)
    shares = with_silence["silence_share"].where(~empty)
    measurements = {
        "epoch": epoch,
        "recordings": len(with_silence),
        "eer_pct": 100 * compute_eer_point(scores, labels)["eer"],
        "score_distance": score_distance(scores, labels),
        "share_bonafide_pct": 100 * shares[labels == "bonafide"].mean(),
        "share_spoof_pct": 100 * shares[labels == "spoof"].mean(),
        "equal_share_bonafide_pct": 100 * with_silence["equal_share"][labels == "bonafide"].mean(),
        "equal_share_spoof_pct": 100 * with_silence["equal_share"][labels == "spoof"].mean(),
        "empty_maps": int(empty.sum()),
    }
    versions = {"identity": with_silence, "trim_both": without_silence}
    long = pd.concat(
        [
            table[["file_id", "label", "score"]].assign(model=MODEL_NAME, mode=MAP_MODE, version=v)
            for v, table in versions.items()
        ],
        ignore_index=True,
    )
    pairs = score_pairs(long)
    changed = changed_table(pairs).set_index("label")
    dependence = {
        "epoch": epoch,
        "recordings": len(pairs),
        "eer_without_pct": 100 * compute_eer_point(pairs["score_without"], pairs["label"])["eer"],
    }
    for label in ("bonafide", "spoof"):
        dependence[f"changed_{label}"] = int(changed.loc[label, "changed"])
        dependence[f"changed_{label}_pct"] = float(changed.loc[label, "changed_pct"])
    return {"measurements": measurements, "dependence": dependence}
