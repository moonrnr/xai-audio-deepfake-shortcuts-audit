"""Resume, error rows and the determinism check, with a fake model (no torch)."""

import csv

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from main_study_scorer.config import LOG_COLUMNS, SCORE_COLUMNS
from main_study_scorer.processing.check_determinism import check_determinism
from main_study_scorer.processing.score_dataset import score_dataset
from main_study_scorer.resume.read_done_keys import read_done_keys

PREFIX = "outputs/main_study/modified_files/01_asvspoof_2019/identity"
RUN_INFO = {
    "scorer_version": "0.2.0",
    "torch_version": "t",
    "cuda_version": "c",
    "cudnn_version": "d",
    "device": "cpu",
    "weights_sha256": "w",
    "model_repo_commit": "g",
    "determinism_check": "ok",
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
            {"mode": "original", "run": "identity", "file_id": "A", "status": "ok"},
            {"mode": "full", "run": "identity", "file_id": "A", "status": "error"},
            {"mode": "full", "run": "identity", "file_id": "B", "status": "ok"},
            {"mode": "full", "run": "gain_-6", "file_id": "A", "status": "ok"},
        ],
    )

    assert read_done_keys(path) == {
        ("original", "identity", "A"),
        ("full", "identity", "B"),
        ("full", "gain_-6", "A"),
    }


def test_read_done_keys_missing_file_and_columns(tmp_path):
    assert read_done_keys(tmp_path / "missing.csv") == set()
    path = tmp_path / "scores.csv"
    write_csv(path, [{"model": "aasist", "mode": "full", "path": "a.wav", "status": "ok"}])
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


def log_path_of(csv_path):
    return csv_path.with_name("aasist_01_asvspoof_2019_scorer_log.csv")


def run(inputs, audio_dir, csv_path, modes=("original", "full"), predict=fake_predict):
    return score_dataset(
        inputs,
        "aasist",
        "01_asvspoof_2019",
        list(modes),
        None,
        predict,
        audio_dir,
        csv_path,
        log_path_of(csv_path),
        RUN_INFO,
        "cpu",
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
    # the fake model returns the input length: the length handling of the modes is unchanged
    assert a_original["score_bonafide"] == "64600.0"  # cut to the first 64,600 samples
    assert a_full["score_bonafide"] == "48000.0"  # whole recording
    assert b_original["score_bonafide"] == "64600.0"  # repeated
    assert a_original["num_samples"] == "48000"
    assert a_original["score_spoof"] == "0.5"
    assert (a_original["run"], a_original["label"]) == ("identity", "bonafide")
    assert "C.wav" in rows[4]["error"]
    assert rows[4]["score_bonafide"] == ""
    assert rows[4]["num_samples"] == ""


def test_score_dataset_log_row(setup):
    """One log row per run of the dataset, with the run values and the counts of both modes."""
    inputs, audio_dir, csv_path = setup

    run(inputs, audio_dir, csv_path)

    logs = read_rows(log_path_of(csv_path))
    assert len(logs) == 1
    assert list(logs[0]) == LOG_COLUMNS
    log = logs[0]
    assert (log["model"], log["dataset"], log["modes"]) == (
        "aasist",
        "01_asvspoof_2019",
        "original full",
    )
    assert (log["n_scored"], log["n_skipped"], log["n_errors"]) == ("4", "0", "2")
    assert (log["weights_sha256"], log["device"], log["determinism_check"]) == ("w", "cpu", "ok")
    assert log["started_utc"].endswith("+00:00")
    assert log["started_utc"] <= log["finished_utc"]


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
    # the error rows stay; the new ok rows of C are appended after them
    assert [(row["file_id"], row["status"]) for row in rows[4:]] == [
        ("C", "error"),
        ("C", "error"),
        ("C", "ok"),
        ("C", "ok"),
    ]
    logs = read_rows(log_path_of(csv_path))
    assert [(log["n_scored"], log["n_skipped"], log["n_errors"]) for log in logs] == [
        ("4", "0", "2"),
        ("2", "4", "0"),
    ]


def test_score_dataset_same_file_id_in_two_runs(setup):
    """The resume key has the run: file A of run gain_-6 is not skipped after run identity."""
    inputs, audio_dir, csv_path = setup
    run(inputs.iloc[:1], audio_dir, csv_path)
    other_run = inputs.iloc[:1].assign(run="gain_-6")

    counts = run(other_run, audio_dir, csv_path)

    assert counts["original"] == {"scored": 1}
    assert counts["full"] == {"scored": 1}


def test_score_dataset_interrupted_writes_log_row(setup):
    """Ctrl+C during the second file: the rows written so far stay and the log row is written
    with the counts until then."""
    inputs, audio_dir, csv_path = setup
    calls = []

    def interrupted_predict(model, model_input, device):
        calls.append(1)
        if len(calls) == 3:  # first mode of the second file
            raise KeyboardInterrupt
        return fake_predict(model, model_input, device)

    with pytest.raises(KeyboardInterrupt):
        run(inputs, audio_dir, csv_path, predict=interrupted_predict)

    assert [(row["file_id"], row["mode"]) for row in read_rows(csv_path)] == [
        ("A", "original"),
        ("A", "full"),
    ]
    logs = read_rows(log_path_of(csv_path))
    assert [(log["n_scored"], log["n_skipped"], log["n_errors"]) for log in logs] == [
        ("2", "0", "0")
    ]


def test_score_dataset_one_mode_then_the_other(setup):
    """Modes are resumed separately: original first, then both -> only full is scored."""
    inputs, audio_dir, csv_path = setup
    run(inputs.iloc[:2], audio_dir, csv_path, modes=["original"])

    counts = run(inputs.iloc[:2], audio_dir, csv_path)

    assert counts["original"] == {"skipped": 2}
    assert counts["full"] == {"scored": 2}


def test_check_determinism_ok():
    waveform = np.linspace(-1, 1, 1000, dtype=np.float32)

    scores = check_determinism(None, fake_predict, waveform, ["original", "full"], "aasist", "cpu")

    assert scores == {"original": (64600.0, -1.0), "full": (1000.0, -1.0)}


def test_check_determinism_fails():
    calls = []

    def changing_predict(model, model_input, device):
        calls.append(1)
        return float(len(calls)), 0.0

    with pytest.raises(RuntimeError, match="determinism check failed"):
        check_determinism(
            None, changing_predict, np.zeros(10, np.float32), ["original"], "aasist", "cpu"
        )


def sonics_like_predict(model, model_input, device):
    """Like predict_sonics: no score_bonafide, one logit in score_spoof."""
    return None, float(model_input.size)


def test_check_determinism_without_score_bonafide():
    waveform = np.linspace(-1, 1, 1000, dtype=np.float32)

    scores = check_determinism(
        None, sonics_like_predict, waveform, ["original"], "sonics_5s", "cpu"
    )

    assert scores == {"original": (None, 80000.0)}


def test_score_dataset_empty_score_bonafide_and_resume(setup):
    """SONICS rows: empty score_bonafide, the logit in score_spoof; a second run skips them."""
    inputs, audio_dir, csv_path = setup
    inputs = inputs.iloc[:2]

    def run_sonics():
        return score_dataset(
            inputs,
            "sonics_5s",
            "01_asvspoof_2019",
            ["original"],
            None,
            sonics_like_predict,
            audio_dir,
            csv_path,
            log_path_of(csv_path),
            RUN_INFO,
            "cpu",
        )

    counts = run_sonics()
    rows = read_rows(csv_path)

    assert counts["original"]["scored"] == 2
    assert [row["score_bonafide"] for row in rows] == ["", ""]
    assert [row["score_spoof"] for row in rows] == ["80000.0", "80000.0"]
    assert [row["status"] for row in rows] == ["ok", "ok"]

    counts = run_sonics()

    assert counts["original"]["skipped"] == 2
    assert counts["original"]["scored"] == 0
    assert len(read_rows(csv_path)) == 2
