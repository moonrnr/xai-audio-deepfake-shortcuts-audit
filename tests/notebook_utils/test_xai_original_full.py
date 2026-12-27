import numpy as np
import pandas as pd

from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.write_map_csv import write_map_csv
from notebook_utils.xai.before_after_rows import before_after_rows
from notebook_utils.xai.full_line_times import full_line_times
from notebook_utils.xai.original_full_axis import original_full_axis
from notebook_utils.xai.original_full_cases import original_full_cases
from notebook_utils.xai.original_full_title import original_full_title


def speech(seconds_silence: float, seconds_speech: float) -> np.ndarray:
    """Silence, then a loud tone, then silence again (16 kHz)."""
    silence = np.zeros(int(seconds_silence * 16000), dtype=np.float32)
    tone = 0.5 * np.sin(np.arange(int(seconds_speech * 16000)) / 5).astype(np.float32)
    return np.concatenate([silence, tone, silence])


def test_cases_take_15b_and_new_15h_cases_with_full_scores():
    """Case 2 of 15h is in 15b, so it is left out; the input text follows the length."""
    speech_cases = pd.DataFrame(
        {"nr": [1], "model": ["aasist"], "true_label": ["bonafide"], "dataset": ["d"],
         "file_id": ["a"], "score_before": [2.0]}
    )  # fmt: skip
    long_cases = pd.DataFrame(
        {"nr": [3, 2], "model": ["aasist"] * 2, "true_label": ["spoof"] * 2, "dataset": ["d"] * 2,
         "file_id": ["b", "a"], "score_before": [-1.0, 2.0], "nr_in_15b": [None, 1]}
    )  # fmt: skip
    scores = pd.DataFrame(
        {"model": ["aasist"] * 4, "dataset": ["d"] * 4, "file_id": ["a", "b", "a", "b"],
         "mode": ["full", "full", "full", "original"], "run": ["trim_both", "trim_both", "gain_-6",
         "trim_both"], "score_before": [-0.5, 3.0, 9.0, 9.0], "score_after": [1.0, -2.0, 9.0, 9.0],
         "num_samples_before": [16000, 80000, 16000, 80000]}
    )  # fmt: skip
    cases = original_full_cases(speech_cases, long_cases, scores)
    assert cases["nr"].tolist() == [1, 3]
    assert cases["input"].tolist() == ["repeated", "cut"]
    assert cases["seconds"].tolist() == [1.0, 5.0]
    assert cases["score_full"].tolist() == [-0.5, 3.0]
    assert cases["decision_original"].tolist() == ["real", "fake"]
    assert cases["decision_full"].tolist() == ["fake", "real"]
    assert cases["decision_full_after"].tolist() == ["real", "fake"]


def test_full_line_times_once_and_cut_only_when_longer():
    """Full: one start and one end, no repeat; the dash-dotted line only after 4.0375 s."""
    short = full_line_times(speech(0.5, 1.0), 64600)
    assert short["repeat"] == [] and short["cut"] == []
    assert len(short["start"]) == 1 and len(short["end"]) == 1
    assert np.isclose(short["start"][0], 0.5, atol=0.05)
    long = full_line_times(speech(0.5, 5.0), 64600)
    assert long["cut"] == [64600 / 16000]
    assert np.isclose(long["end"][0], 5.5, atol=0.05)


def test_rows_read_mode_full_with_its_own_end(tmp_path):
    """Right column: the maps of the mode full, the last time edge = the length given."""
    for run, mode, n_columns in (("run_03", "original", 2), ("run_05", "full", 3)):
        for map_name, background in (
            ("feature_ablation", "zeros"),
            ("feature_ablation", "noise"),
            ("ig_200", "zeros"),
            ("ig_200", "noise"),
            ("grad_cam", None),
        ):
            path = map_path(
                tmp_path / run, "aasist", map_name, background, "main", mode, "X", ".csv"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            edges = np.append(np.arange(n_columns) * 2.0, 99.0)  # the last edge is not kept
            write_map_csv(path, np.ones((2, n_columns)), [0, 4000, 8000], edges)
    rows = before_after_rows(
        {"model": "aasist", "file_id": "X"},
        tmp_path / "run_03",
        tmp_path / "run_05",
        ("original", "full"),
        (None, 5.5),
    )
    left, right = rows[0]["maps"]
    assert left["s_edges"].tolist() == [0, 2, 4.0375]
    assert right["s_edges"].tolist() == [0, 2, 4, 5.5]


def test_title_has_two_lines():
    case = pd.Series(
        {"nr": 19, "model": "rawnet2", "file_id": "DF_E_2171603", "dataset": "03_asvspoof_2021_df",
         "seconds": 1.0875, "true_label": "spoof", "decision_original": "fake",
         "score_original": -4.54, "decision_full": "real", "score_full": 6.3612}
    )  # fmt: skip
    assert original_full_title(case) == (
        "#19 | rawnet2 | DF_E_2171603 (ASVspoof 2021 DF) | 1.09 s\n"
        "true label: spoof | original: fake, score -4.54 | full: real, score 6.36"
    )


def test_axis_is_the_same_and_marks_the_part_without_data():
    """Short: axis to 4.0375 s, no data on the right; long: no data on the left; 23 samples
    shorter (case 18): nothing is marked."""
    short = original_full_axis(16000, 64600)
    assert short == {"end": 4.0375, "no_data": [None, (1.0, 4.0375)]}
    long = original_full_axis(80000, 64600)
    assert long == {"end": 5.0, "no_data": [(4.0375, 5.0), None]}
    almost = original_full_axis(64577, 64600)
    assert almost == {"end": 4.0375, "no_data": [None, None]}
