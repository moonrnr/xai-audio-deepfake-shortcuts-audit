import math


def explained_from_scorer(score_bonafide: float | None, score_spoof: float) -> float:
    """Explained score from the two scores of the scorer (its predict functions or its CSV).

    - speech models: score_bonafide - score_spoof (logit bona fide - logit spoof; for RawNet2 the
      difference of the log-probabilities, which equals the difference of its logits);
      > 0 = bona fide;
    - SONICS (no score_bonafide: None, or empty = NaN in the CSV): the logit "fake";
      > 0 = fake.

    :param score_bonafide: Score of class bona fide, None or NaN for SONICS.
    :param score_spoof: Score of class spoof (SONICS: the logit fake).
    :returns: The explained score.
    """
    if score_bonafide is None or math.isnan(score_bonafide):
        return float(score_spoof)
    return float(score_bonafide - score_spoof)
