import numpy as np


def score_distance(scores, labels) -> float:
    """How far apart the scores of the two classes are, in standard deviations.

    distance = (mean score of bona fide - mean score of spoof) / pooled standard deviation, with
    pooled = the root of the mean of the two sample variances (ddof = 1).

    Example: bona fide scores 1 and 3 (mean 2, variance 2), spoof -1 and -3 (mean -2, variance 2):
    pooled = root of 2 = 1.41, distance = 4 / 1.41 = 2.83.

    :param scores: 1-D array-like of scores, higher = more bona fide.
    :param labels: 1-D array-like of the same length with "bonafide" or "spoof".
    :returns: The distance (NaN with fewer than two recordings of a class).
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    bonafide, spoof = scores[labels == "bonafide"], scores[labels == "spoof"]
    if bonafide.size < 2 or spoof.size < 2:
        return float("nan")
    pooled = np.sqrt((bonafide.var(ddof=1) + spoof.var(ddof=1)) / 2)
    return float((bonafide.mean() - spoof.mean()) / pooled)
