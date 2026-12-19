"""Resume, error rows and the determinism check, with a fake model (no torch)."""

import csv

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from main_study_scorer.config import SCORE_COLUMNS
from main_study_scorer.processing.check_determinism import check_determinism
from main_study_scorer.processing.score_dataset import score_dataset
from main_study_scorer.resume.read_done_keys import read_done_keys

PREFIX = "outputs/main_study/modified_files/01_asvspoof_2019/identity"
FIXED = {
    "scorer_version": "0.1.0",
    "torch_version": "t",
    "cuda_version": "c",
    "cudnn_version": "d",
    "device": "cpu",
    "weights_sha256": "w",
    "model_repo_commit": "g",
}


def fake_predict(model, model_input, device):
    """Scores from the input: its length and its first sample."""
    return float(model_input.size), float(model_input[0])


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_read_done_keys_only_ok_rows(tmp_path):
    path = tmp_path / "scores.csv"
    write_csv(
        path,
        [
            {"model": "aasist", "mode": "original", "path": "a.wav", "status": "ok"},
            {"model": "aasist", "mode": "full", "path": "a.wav", "status": "error"},
            {"model": "aasist", "mode": "full", "path": "b.wav", "status": "ok"},
        ],
    )

    assert read_done_keys(path) == {("aasist", "original", "a.wav"), ("aasist", "full", "b.wav")}


def test_read_done_keys_missing_file_and_columns(tmp_path):
    assert read_done_keys(tmp_path / "missing.csv") == set()
    path = tmp_path / "scores.csv"
    write_csv(path, [{"model": "aasist", "path": "a.wav"}])
    with pytest.raises(ValueError, match="missing columns"):
        read_done_keys(path)


@pytest.fixture
def setup(tmp_path):
    """Two files in the audio folder (A: 3 s, B: 1 s) and one missing file (C)."""
    audio_dir = tmp_path / "audio"
    folder = audio_dir / "01_asvspoof_2019" / "identity"
    folder.mkdir(parents=True)
    sf.write(folder / "A.wav", np.full(48000, 0.5, dtype=np.float32), 16000, subtype="FLOAT")
    sf.write(folder / "B.wav", np.full(16000, 0.25, dtype=np.float32), 16000, subtype="FLOAT")
    inputs = pd.DataFrame(
        {
            "dataset": "01_asvspoof_2019",
            "run": "identity",
            "file_id": ["A", "B", "C"],
            "label": ["bonafide", "spoof", "spoof"],
            "path": [f"{PREFIX}/A.wav", f"{PREFIX}/B.wav", f"{PREFIX}/C.wav"],
        }
    )
    return inputs, audio_dir, tmp_path / "scores" / "aasist_01_asvspoof_2019.csv"


def run(inputs, audio_dir, csv_path, modes=("original", "full")):
    return score_dataset(
        inputs, "aasist", list(modes), None, fake_predict, audio_dir, csv_path, FIXED, "cpu"
    )


def test_score_dataset_rows_and_errors(setup):
    inputs, audio_dir, csv_path = setup

    counts = run(inputs, audio_dir, csv_path)

    assert counts["original"] == {"scored": 2, "error": 1}
    assert counts["full"] == {"scored": 2, "error": 1}
    rows = read_rows(csv_path)
    assert list(rows[0]) == SCORE_COLUMNS
    assert [(row["file_id"], row["mode"], row["status"]) for row in rows] == [
        ("A", "original", "ok"),
        ("A", "full", "ok"),
        ("B", "original", "ok"),
        ("B", "full", "ok"),
        ("C", "original", "error"),
        ("C", "full", "error"),
    ]
    a_original, a_full, b_original = rows[0], rows[1], rows[2]
    assert a_original["input_samples"] == "64600"  # cut to the first 64,600 samples
    assert a_full["input_samples"] == "48000"  # whole recording
    assert b_original["input_samples"] == "64600"  # repeated
    assert a_original["num_samples"] == "48000"
    assert a_original["duration_s"] == "3.0"
    assert a_original["score_bonafide"] == "64600.0"
    assert a_original["score_spoof"] == "0.5"
    assert a_original["weights_sha256"] == "w"
    assert "C.wav" in rows[4]["error"]
    assert rows[4]["score_bonafide"] == ""


def test_score_dataset_resume(setup):
    """A second run skips the ok rows and scores only the error rows again."""
    inputs, audio_dir, csv_path = setup
    run(inputs, audio_dir, csv_path)
    sf.write(
        audio_dir / "01_asvspoof_2019" / "identity" / "C.wav",
        np.full(100, 0.1, dtype=np.float32),
        16000,
        subtype="FLOAT",
    )

    counts = run(inputs, audio_dir, csv_path)

    assert counts["original"] == {"skipped": 2, "scored": 1}
    assert counts["full"] == {"skipped": 2, "scored": 1}
    rows = read_rows(csv_path)
    assert len(rows) == 8
    assert [(row["file_id"], row["status"]) for row in rows[6:]] == [("C", "ok"), ("C", "ok")]


def test_score_dataset_one_mode_then_the_other(setup):
    """Modes are resumed separately: original first, then both -> only full is scored."""
    inputs, audio_dir, csv_path = setup
    run(inputs.iloc[:2], audio_dir, csv_path, modes=["original"])

    counts = run(inputs.iloc[:2], audio_dir, csv_path)

    assert counts["original"] == {"skipped": 2}
    assert counts["full"] == {"scored": 2}


def test_check_determinism_ok():
    waveform = np.linspace(-1, 1, 1000, dtype=np.float32)

    scores = check_determinism(None, fake_predict, waveform, ["original", "full"], 64600, "cpu")

    assert scores == {"original": (64600.0, -1.0), "full": (1000.0, -1.0)}


def test_check_determinism_fails():
    calls = []

    def changing_predict(model, model_input, device):
        calls.append(1)
        return float(len(calls)), 0.0

    with pytest.raises(RuntimeError, match="determinism check failed"):
        check_determinism(
            None, changing_predict, np.zeros(10, np.float32), ["original"], 64600, "cpu"
        )
