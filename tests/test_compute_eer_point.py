import numpy as np
import pytest

from xai_audio_deepfake_shortcuts_audit.evaluation.compute_eer_point import compute_eer_point
from xai_audio_deepfake_shortcuts_audit.prototype.compute_eer import compute_eer

LABELS = ["spoof", "spoof", "bonafide", "bonafide"]


def test_perfect_separation():
    """Spoof 1, 2 and bona fide 3, 4: no error; the threshold is the highest spoof score."""
    point = compute_eer_point([1, 2, 3, 4], LABELS)
    assert point == {"eer": 0.0, "threshold": 2.0, "miss_rate": 0.0, "false_alarm_rate": 0.0}


def test_reversed_scores():
    """Every bona fide below every spoof: both rates are 1 at the EER point."""
    point = compute_eer_point([4, 3, 2, 1], LABELS)
    assert point == {"eer": 1.0, "threshold": 2.0, "miss_rate": 1.0, "false_alarm_rate": 1.0}


def test_half_overlap():
    """Sorted: spoof 1, bona fide 2, spoof 3, bona fide 4: at threshold 2 one of two bona fide
    is missed and one of two spoof is accepted, so both rates and the EER are 0.5."""
    point = compute_eer_point([1, 3, 2, 4], LABELS)
    assert point == {"eer": 0.5, "threshold": 2.0, "miss_rate": 0.5, "false_alarm_rate": 0.5}


def test_equal_scores():
    """All scores equal: the stable sort keeps bona fide first, so both rates reach 1 at the
    same point and the EER is 1 (a property of the authors' algorithm)."""
    point = compute_eer_point([5, 5, 5, 5], LABELS)
    assert point == {"eer": 1.0, "threshold": 5.0, "miss_rate": 1.0, "false_alarm_rate": 1.0}


def test_different_class_sizes():
    """One bona fide (3) and three spoof (1, 2, 4): one spoof above every bona fide gives a
    false-alarm rate of 1/3 at the point where nothing is missed."""
    point = compute_eer_point([1, 2, 3, 4], ["spoof", "spoof", "bonafide", "spoof"])
    assert point["eer"] == pytest.approx(1 / 6)
    assert point["threshold"] == 2.0
    assert point["miss_rate"] == 0.0
    assert point["false_alarm_rate"] == pytest.approx(1 / 3)


def test_same_eer_as_compute_eer():
    """The EER equals the one of the existing compute_eer on random scores."""
    rng = np.random.default_rng(0)
    labels = np.array(["bonafide"] * 100 + ["spoof"] * 100)
    scores = np.concatenate([rng.normal(1, 1, 100), rng.normal(0, 1, 100)])
    assert compute_eer_point(scores, labels)["eer"] == compute_eer(scores, labels)


@pytest.mark.parametrize(
    ("scores", "labels"),
    [
        ([1, 2], ["bonafide", "fake"]),
        ([1, 2], ["bonafide", "bonafide"]),
        ([1, 2, 3], ["bonafide", "spoof"]),
    ],
)
def test_wrong_input(scores, labels):
    """An unknown label, a missing class or different lengths raise ValueError."""
    with pytest.raises(ValueError):
        compute_eer_point(scores, labels)
