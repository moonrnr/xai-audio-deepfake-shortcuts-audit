import numpy as np
import pandas as pd

from main_study_explainer.config import LOG_COLUMNS
from main_study_explainer.output.map_path import map_path
from notebook_utils.xai.pilot_recordings import pilot_recordings
from notebook_utils.xai.read_explainer_log import read_explainer_log
from notebook_utils.xai.speech_bound_times import speech_bound_times


def write_log(output_dir, model_name, rows, make_maps=True):
    """Write a small explainer log (and empty map files of its ok rows)."""
    table = pd.DataFrame([{column: "" for column in LOG_COLUMNS} | row for row in rows])
    folder = {"aasist": "01_aasist", "rawnet2": "02_rawnet2"}[model_name]
    (output_dir / folder).mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / folder / f"{model_name}_explainer_log.csv", index=False)
    for row in rows:
        if make_maps and row["status"] == "ok":
            path = map_path(
                output_dir,
                model_name,
                row["map"],
                row["background"],
                "main",
                "original",
                row["file_id"],
                ".csv",
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("hz,0\n0,0\n")


def row(file_id, background, status="ok", score=1.0, label="bonafide"):
    return {
        "dataset": "01_asvspoof_2019",
        "file_id": file_id,
        "label": label,
        "map": "occlusion",
        "background": background,
        "status": status,
        "score_recording": score,
    }


def test_read_explainer_log_keeps_last_ok_row(tmp_path):
    """Error rows are dropped, a map computed twice keeps its last row, ids stay text."""
    write_log(
        tmp_path,
        "aasist",
        [
            row("0601", "zeros", "error"),
            row("0601", "zeros", score=1.0),
            row("0601", "zeros", score=2.0),
        ],
    )
    log = read_explainer_log(tmp_path, "aasist")
    assert log["file_id"].tolist() == ["0601"]
    assert log["score_recording"].tolist() == [2.0]


def test_pilot_recordings_needs_all_models_and_backgrounds(tmp_path):
    """A recording counts only with ok maps of every model for both backgrounds."""
    both = [
        row("A", "zeros"),
        row("A", "noise"),
        row("B", "zeros", label="spoof"),
        row("B", "noise", label="spoof"),
    ]
    write_log(tmp_path, "aasist", both + [row("C", "zeros"), row("C", "noise")])
    write_log(tmp_path, "rawnet2", both[:3] + [row("B", "noise", "error", label="spoof")])
    chosen = pilot_recordings(tmp_path, ["aasist", "rawnet2"], "occlusion", ["zeros", "noise"])
    assert chosen["file_id"].tolist() == ["A"]
    assert list(chosen.columns) == ["dataset", "file_id", "label", "score_aasist", "score_rawnet2"]


def test_speech_bound_times_of_a_repeated_recording():
    """A recording of 1 s in a 2.5 s input: three copies, the last end is cut off."""
    waveform = np.zeros(16000)
    waveform[4000:12000] = np.sin(np.arange(8000) / 5)
    times = speech_bound_times(waveform, 40000)
    assert times["repeat"] == [1.0, 2.0]
    assert len(times["start"]) == 3 and len(times["end"]) == 2
    assert np.allclose(np.diff(times["start"]), 1.0)
    assert 0.2 < times["start"][0] < 0.3 and 0.7 < times["end"][0] < 0.8


def test_speech_bound_times_of_a_long_recording():
    """A recording longer than the input is not repeated; an end after the input is dropped."""
    waveform = np.zeros(80000)
    waveform[8000:72000] = np.sin(np.arange(64000) / 5)
    times = speech_bound_times(waveform, 64600)
    assert times["repeat"] == [] and times["end"] == []
    assert len(times["start"]) == 1
