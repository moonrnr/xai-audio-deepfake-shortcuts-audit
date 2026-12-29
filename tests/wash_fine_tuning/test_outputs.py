import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import soundfile as sf

from wash_fine_tuning.config import SCORE_COLUMNS
from wash_fine_tuning.maps import grad_cam_recording as grad_cam_module
from wash_fine_tuning.output.format_summary import format_summary
from wash_fine_tuning.output.part_is_finished import part_is_finished
from wash_fine_tuning.output.stage_1_paths import stage_1_paths
from wash_fine_tuning.output.write_csv import write_csv
from wash_fine_tuning.parse_arguments import parse_arguments
from wash_fine_tuning.scores import score_recordings as score_module
from wash_fine_tuning.scores.scores_part import scores_part

CODE = """
import sys
from wash_fine_tuning.cli import main
try:
    main(["--help"])
except SystemExit as exit:
    assert exit.code == 0
assert "torch" not in sys.modules and "captum" not in sys.modules
print("no torch")
"""


def test_help_without_torch():
    result = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--limit" in result.stdout and "no torch" in result.stdout


def test_arguments():
    assert parse_arguments(["--model", "aasist_l"]).parts == ["scores", "maps", "times"]
    assert parse_arguments(["--model", "aasist"]).parts == ["scores", "maps"]
    assert parse_arguments(["--model", "aasist_l", "--part", "times", "scores"]).parts == [
        "scores",
        "times",
    ]
    with pytest.raises(SystemExit):
        parse_arguments(["--model", "aasist", "--part", "times"])
    with pytest.raises(SystemExit):
        parse_arguments(["--model", "aasist", "--limit", "2", "--output-dir", "test"])
    args = ["--model", "aasist", "--limit", "2", "--output-dir", "a", "--raw-dir", "b"]
    assert parse_arguments(args).limit == 2


def test_paths():
    paths = stage_1_paths("out", "raw", "aasist_l")
    assert paths["scores"] == Path("out/aasist_l/aasist_l_scores.csv")
    assert paths["maps"] == Path("out/aasist_l/grad_cam_main_original")
    assert paths["raw"] == Path("raw/aasist_l/grad_cam_main_original")
    assert paths["log"] == Path("out/aasist_l/aasist_l_explainer_log.csv")
    assert paths["times"] == Path("out/aasist_l/aasist_l_map_times.csv")


def test_part_is_finished_only_with_all_rows_ok(tmp_path):
    path = tmp_path / "part.csv"
    assert not part_is_finished(path, 2)
    write_csv(
        path,
        [{"status": "ok", "error": None}, {"status": "ok", "error": None}],
        ["status", "error"],
    )
    assert part_is_finished(path, 2)
    assert not part_is_finished(path, 3)
    write_csv(
        path,
        [{"status": "ok", "error": None}, {"status": "error", "error": "x"}],
        ["status", "error"],
    )
    assert not part_is_finished(path, 2)


def test_summary_text():
    summaries = [
        {"part": "scores", "ready": 4, "expected": 4, "errors": []},
        {"part": "maps", "ready": 1, "expected": 2, "errors": ["LA_E_2: ValueError: bad"]},
    ]
    text = format_summary("aasist_l", summaries)
    assert "scores  4 of 4 ready, 0 errors" in text
    assert "maps    1 of 2 ready, 1 errors" in text
    assert "error LA_E_2: ValueError: bad" in text


def fake_audio(tmp_path, file_ids, broken=None):
    for version in ("identity", "trim_both"):
        folder = tmp_path / "audio" / "01_asvspoof_2019" / version
        folder.mkdir(parents=True)
        for number, file_id in enumerate(file_ids):
            if (version, file_id) != broken:
                sf.write(
                    folder / f"{file_id}.wav", [0.1 * (number + 1)] * 100, 16000, subtype="FLOAT"
                )
    return tmp_path / "audio"


def test_scores_part_with_a_fake_model(tmp_path, monkeypatch, capsys):
    """Rows, the error row of a missing file, the replacement of an unfinished file and the skip
    of a finished one, with a fake predict (no torch)."""
    recordings = pd.DataFrame({"file_id": ["LA_E_1", "LA_E_2"], "label": ["bonafide", "spoof"]})
    monkeypatch.setattr(
        score_module, "predict_aasist", lambda model, model_input, device: (model_input[0], 1.0)
    )
    csv_path = tmp_path / "scores.csv"
    audio_dir = fake_audio(tmp_path, ["LA_E_1", "LA_E_2"], broken=("trim_both", "LA_E_2"))

    summary = scores_part(None, "aasist_l", recordings, audio_dir, csv_path, "cpu")

    with open(csv_path, newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == SCORE_COLUMNS and len(rows) == 8
    first = rows[0]
    assert (first["model"], first["mode"], first["version"], first["file_id"]) == (
        "aasist_l",
        "original",
        "identity",
        "LA_E_1",
    )
    assert float(first["score"]) == pytest.approx(float(first["score_bonafide"]) - 1.0)
    assert first["num_samples"] == "100"
    assert [row["status"] for row in rows].count("error") == 2  # trim_both LA_E_2, both modes
    assert summary["ready"] == 6 and summary["expected"] == 8 and len(summary["errors"]) == 2

    (audio_dir / "01_asvspoof_2019" / "identity" / "LA_E_2.wav").replace(
        audio_dir / "01_asvspoof_2019" / "trim_both" / "LA_E_2.wav"
    )
    sf.write(audio_dir / "01_asvspoof_2019" / "identity" / "LA_E_2.wav", [0.2] * 100, 16000)
    summary = scores_part(None, "aasist_l", recordings, audio_dir, csv_path, "cpu")
    assert "computed again and the file is replaced" in capsys.readouterr().out
    assert summary["ready"] == 8 and not summary["errors"]

    summary = scores_part(None, "aasist_l", recordings, audio_dir, csv_path, "cpu")
    assert "is finished (8 rows, all ok), skipped" in capsys.readouterr().out


def test_grad_cam_recording_skips_and_logs_an_error(tmp_path, monkeypatch):
    """An existing map is skipped; an error goes to the log with its message (no torch)."""
    paths = stage_1_paths(tmp_path / "out", tmp_path / "raw", "aasist_l")
    recording = pd.DataFrame({"file_id": ["LA_E_1"], "label": ["bonafide"]}).iloc[0]

    def broken_context(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(grad_cam_module, "recording_context", broken_context)
    result = grad_cam_module.grad_cam_recording(recording, None, "aasist_l", paths, "a", "cpu", {})
    assert result["status"] == "error"
    log = pd.read_csv(paths["log"])
    assert log["model"].tolist() == ["aasist_l"]
    assert log["error"].tolist() == ["RuntimeError: CUDA out of memory"]

    paths["maps"].mkdir(parents=True)
    (paths["maps"] / "LA_E_1.csv").touch()
    result = grad_cam_module.grad_cam_recording(recording, None, "aasist_l", paths, "a", "cpu", {})
    assert result["status"] == "ok" and len(pd.read_csv(paths["log"])) == 1
