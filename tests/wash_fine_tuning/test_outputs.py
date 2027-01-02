import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import soundfile as sf

from wash_fine_tuning.config import SCORE_COLUMNS
from wash_fine_tuning.maps import map_recording as map_module
from wash_fine_tuning.output.check_scores_file import check_scores_file
from wash_fine_tuning.output.format_summary import format_summary
from wash_fine_tuning.output.map_folder import map_folder
from wash_fine_tuning.output.part_is_finished import part_is_finished
from wash_fine_tuning.output.result_paths import result_paths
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
    assert "--recordings" in result.stdout and "no torch" in result.stdout


BASE = ["--recordings", "m.csv", "--output-dir", "o"]
MAPS = ["--maps", "ig", "grad_cam", "--raw-dir", "r"]


def test_arguments():
    """Parts and maps in their fixed order; maps needs --maps and --raw-dir, and both need maps;
    only scores needs no --raw-dir; no --model and no part times any more."""
    args = parse_arguments([*BASE, "--parts", "maps", "scores", *MAPS])
    assert args.parts == ["scores", "maps"] and args.maps == ["grad_cam", "ig"]
    args = parse_arguments([*BASE, "--parts", "scores"])
    assert args.maps == [] and args.raw_dir is None
    for wrong in (
        ["--parts", "maps", "--raw-dir", "r"],
        ["--parts", "maps", "--maps", "ig"],
        ["--parts", "scores", "--maps", "ig"],
        ["--parts", "scores", "--raw-dir", "r"],
        ["--parts", "times"],
        ["--parts", "scores", "--limit", "0"],
        ["--parts", "scores", "--model", "aasist_l"],
    ):
        with pytest.raises(SystemExit):
            parse_arguments([*BASE, *wrong])
    with pytest.raises(SystemExit):  # --output-dir is required
        parse_arguments(["--recordings", "m.csv", "--parts", "scores"])


def test_map_folders_as_run_03():
    assert map_folder("grad_cam", None) == "grad_cam_main_original"
    assert map_folder("ig_200", "zeros") == "ig_200_zeros_main_original"
    assert map_folder("feature_ablation", "noise") == "feature_ablation_noise_main_original"


def test_check_scores_file_protects_other_lists(tmp_path):
    """Recordings of another list or another format stop the program; a subset is fine."""
    path = tmp_path / "scores.csv"
    recordings = pd.DataFrame(
        {"dataset": ["01_asvspoof_2019"] * 2, "file_id": ["LA_E_1", "LA_E_2"]}
    )
    check_scores_file(path, recordings)  # no file yet
    rows = [
        {column: "" for column in SCORE_COLUMNS}
        | {"dataset": "01_asvspoof_2019", "file_id": "LA_E_1"}
    ]
    write_csv(path, rows, SCORE_COLUMNS)
    check_scores_file(path, recordings)
    with pytest.raises(ValueError, match="not in the list"):
        check_scores_file(path, recordings.iloc[1:])
    pd.DataFrame({"mode": ["original"], "file_id": ["LA_E_1"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="another header"):
        check_scores_file(path, recordings)


def test_paths():
    paths = result_paths("out", "raw", "aasist_l")
    assert paths == {
        "scores": Path("out/aasist_l/aasist_l_scores.csv"),
        "log": Path("out/aasist_l/aasist_l_explainer_log.csv"),
        "raw": Path("raw/aasist_l"),
    }
    assert result_paths("out", None, "aasist_l")["raw"] is None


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
    recordings = pd.DataFrame(
        {
            "dataset": "01_asvspoof_2019",
            "file_id": ["LA_E_1", "LA_E_2"],
            "label": ["bonafide", "spoof"],
        }
    )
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
    assert (
        first["model"],
        first["dataset"],
        first["mode"],
        first["version"],
        first["file_id"],
    ) == (
        "aasist_l",
        "01_asvspoof_2019",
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


def test_map_recording_skips_and_logs_an_error(tmp_path, monkeypatch):
    """An existing map is skipped; an error goes to the log with its message, the map name of
    IG (ig_200) and the dataset of the recording (no torch)."""
    paths = result_paths(tmp_path / "out", tmp_path / "raw", "aasist_l")
    recording = pd.DataFrame(
        {"dataset": ["04_in_the_wild"], "file_id": ["0601"], "label": ["bonafide"]}
    ).iloc[0]

    def broken_context(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(map_module, "recording_context", broken_context)
    job = ("ig", "ig_200", "noise")
    result = map_module.map_recording(job, recording, None, "aasist_l", paths, "a", "cpu", {})
    assert result["status"] == "error" and result["new"]
    log = pd.read_csv(paths["log"], dtype={"file_id": str})
    assert log[["dataset", "file_id", "method", "map", "background"]].values.tolist() == [
        ["04_in_the_wild", "0601", "ig_200", "ig_200", "noise"]
    ]
    assert log["error"].tolist() == ["RuntimeError: CUDA out of memory"]

    folder = tmp_path / "out" / "aasist_l" / "ig_200_noise_main_original"
    folder.mkdir(parents=True)
    (folder / "0601.csv").touch()
    result = map_module.map_recording(job, recording, None, "aasist_l", paths, "a", "cpu", {})
    assert result["status"] == "ok" and not result["new"] and len(pd.read_csv(paths["log"])) == 1
