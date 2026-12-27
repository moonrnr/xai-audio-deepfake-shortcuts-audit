import numpy as np
import pandas as pd
import soundfile as sf

from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.write_map_csv import write_map_csv
from notebook_utils.xai.before_after_line_times import before_after_line_times
from notebook_utils.xai.before_after_rows import before_after_rows
from notebook_utils.xai.before_after_spectrograms import before_after_spectrograms
from notebook_utils.xai.case_title import case_title
from notebook_utils.xai.read_model_input import read_model_input

CASE = pd.Series(
    {
        "nr": 6,
        "model": "aasist",
        "true_label": "spoof",
        "change": "fake -> real",
        "dataset": "01_asvspoof_2019",
        "file_id": "LA_E_8664488",
        "score_before": -0.17,
        "score_after": 1.09,
    }
)


def speech(seconds_silence: float, seconds_speech: float) -> np.ndarray:
    """Silence, then a loud tone, then silence again (16 kHz)."""
    silence = np.zeros(int(seconds_silence * 16000), dtype=np.float32)
    tone = 0.5 * np.sin(np.arange(int(seconds_speech * 16000)) / 5).astype(np.float32)
    return np.concatenate([silence, tone, silence])


def test_line_times_of_speech_and_songs():
    """Before: speech bounds and repeats; after: only repeats; a short song: one end line.

    The recording lasts 2 s, so in the input of 4.04 s copies start at 2 s and at 4 s.
    """
    waveform = speech(0.5, 1.0)
    before = before_after_line_times(waveform, 64600, is_song=False, with_speech=True)
    after = before_after_line_times(waveform, 64600, is_song=False, with_speech=False)
    assert len(before["start"]) == 2 and len(before["end"]) == 2
    assert np.allclose(before["repeat"], [2.0, 4.0])
    assert after == {"start": [], "end": [], "repeat": before["repeat"]}
    short_song = before_after_line_times(np.ones(16000), 80000, is_song=True, with_speech=False)
    assert short_song == {"start": [], "end": [], "repeat": [1.0]}
    long_song = before_after_line_times(np.ones(90000), 80000, is_song=True, with_speech=False)
    assert long_song["repeat"] == []


def test_spectrograms_share_the_loudest_value():
    """0 dB = the loudest value of both inputs; the quieter input stays below 0 dB."""
    loud = speech(0.5, 1.0)
    quiet = loud / 10
    spectrograms = before_after_spectrograms([quiet, loud])
    assert np.isclose(spectrograms[1]["values"].max(), 0.0)
    assert np.isclose(spectrograms[0]["values"].max(), -20.0, atol=0.01)
    assert np.array_equal(spectrograms[0]["s_edges"], spectrograms[1]["s_edges"])


def test_rows_share_one_limit_per_method(tmp_path):
    """Feature ablation: one limit from its 4 maps; Grad-CAM: empty cells are left out."""
    maps = {
        ("feature_ablation", "zeros"): 1.0,
        ("feature_ablation", "noise"): 2.0,
        ("ig_200", "zeros"): 3.0,
        ("ig_200", "noise"): 3.0,
        ("grad_cam", None): 0.5,
    }
    for run, factor in (("run_03", 1.0), ("run_04", 2.0)):
        for (map_name, background), value in maps.items():
            values = np.full((2, 2), value * factor)
            if map_name == "grad_cam":
                values[1] = np.nan
            path = map_path(
                tmp_path / run, "aasist", map_name, background, "main", "original", "X", ".csv"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            write_map_csv(path, values, [0, 4000, 8000], [0, 2, 4.0375])
    rows = before_after_rows(
        {"model": "aasist", "file_id": "X"}, *(tmp_path / r for r in ("run_03", "run_04"))
    )
    assert [row["name"] for row in rows] == ["feature_ablation"] * 2 + ["ig_200"] * 2 + ["grad_cam"]
    assert all(row["kind"] == "cells" for row in rows)
    values = np.repeat([1.0, 2.0, 2.0, 4.0], 4)
    assert rows[0]["limit"] == rows[1]["limit"]
    assert np.isclose(rows[0]["limit"], np.percentile(values, 99))
    assert np.isclose(rows[4]["limit"], np.percentile([0.5] * 2 + [1.0] * 2, 99))


def test_case_title_has_two_lines():
    """The title of case 6 as in the task."""
    assert case_title(CASE) == (
        "#6 | aasist | LA_E_8664488 (ASVspoof 2019 LA)\n"
        "true label: spoof | decision: fake → real | score: -0.17 → 1.09"
    )


def test_read_model_input_reads_the_variant(tmp_path):
    """The variant chooses the file; the short recording is repeated to 64,600 samples."""
    for variant, value in (("identity", 0.1), ("trim_both", 0.2)):
        path = audio_file_path(tmp_path, "01_asvspoof_2019", "X", variant)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.full(16000, value, dtype=np.float32), 16000, subtype="FLOAT")
    for variant, value in (("identity", 0.1), ("trim_both", 0.2)):
        waveform, model_input = read_model_input(
            tmp_path, "01_asvspoof_2019", "X", "aasist", variant
        )
        assert waveform.size == 16000 and model_input.size == 64600
        assert np.allclose(model_input, value)
