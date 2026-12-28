import numpy as np
import pandas as pd

from notebook_utils.xai.column_overlap import column_overlap
from notebook_utils.xai.high_band_share import high_band_share
from notebook_utils.xai.shortcut_means import shortcut_means
from notebook_utils.xai.silence_share import silence_share
from notebook_utils.xai.speech_intervals import speech_intervals


def test_column_overlap_counts_parts_of_columns():
    """A column half inside an interval gives 0.5; two intervals add up."""
    inside = column_overlap([0, 1, 2, 3], [(0.5, 1.5), (2.0, 3.0)])
    assert np.allclose(inside, [0.5, 0.5, 1.0])


def test_speech_intervals_end_a_cut_copy_at_the_end_of_the_input():
    """The second copy starts in the input but its end is after it."""
    times = {"start": [0.2, 2.2], "end": [1.8], "repeat": [2.0]}
    assert speech_intervals(times, 4.0375) == [(0.2, 1.8), (2.2, 4.0375)]


def test_silence_share_counts_the_silent_part_and_leaves_out_empty_cells():
    """Speech 0.5-2.0 s: column 1 is half silent, column 3 is silent; NaN is left out."""
    values = np.array([[2.0, -1.0, 1.0], [np.nan, 1.0, 1.0]])
    # importance per column 2, 2, 2 (total 6); silent part 0.5, 0, 1
    share = silence_share(values, [0.0, 1.0, 2.0, 3.0], [(0.5, 2.0)])
    assert np.isclose(share, 100 * (0.5 * 2 + 1 * 2) / 6)


def test_silence_share_in_mode_full_uses_the_real_end_of_the_recording():
    """Mode full: a made-up 1 x 3 map of a recording of 2.5 s, the last column 2.0-2.5 s,
    silence 0-0.5 s and 2.25-2.5 s."""
    values = np.array([[1.0, 1.0, 2.0]])
    share = silence_share(values, [0.0, 1.0, 2.0, 2.5], [(0.5, 2.25)])
    # column 1 half silent (0.5 of 1), column 3 half silent (1 of 2): 1.5 of 4
    assert np.isclose(share, 100 * 1.5 / 4)


def test_high_band_share_leaves_out_the_time_after_the_end_of_the_song():
    """Two bands (0-4000, 4000-8000 Hz), shortcut from 4000 Hz; the song ends at 1.5 s, so the
    second column counts half and the third not at all."""
    values = np.array([[1.0, 2.0, 5.0], [1.0, 0.0, 5.0]])
    share = high_band_share(values, [0, 1, 2, 3], [0, 4000, 8000], 1.5, low_hz=4000)
    # low band 1 + 0.5 * 2 = 2, high band 1 + 0 = 1
    assert np.isclose(share, 100 / 3)


def test_shortcut_means_takes_the_mean_over_the_recordings():
    """Two recordings of one model: the mean of their shares, in the order of the maps."""
    table = pd.DataFrame(
        {
            "model": ["aasist"] * 4,
            "dataset": ["d"] * 4,
            "file_id": ["a", "a", "b", "b"],
            "label": ["bonafide"] * 4,
            "method": ["ig_200", "grad_cam"] * 2,
            "background": ["zeros", ""] * 2,
            "share": [10.0, 50.0, 30.0, 70.0],
            "equal_share": [20.0, 20.0, 40.0, 40.0],
        }
    )
    means = shortcut_means(table, ["aasist"], [("grad_cam", None), ("ig_200", "zeros")])
    assert means["map"].tolist() == ["Grad-CAM", "IG – zeros"]
    assert means["aasist"].tolist() == [60.0, 20.0]
    assert means["equal_share"].tolist() == [30.0, 30.0]
    assert means["recordings"].tolist() == [2, 2]
