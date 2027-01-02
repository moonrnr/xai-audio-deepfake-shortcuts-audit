import importlib.util
from pathlib import Path

import pandas as pd
import pytest

PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "wash_fine_tuning"
    / "make_stage_4_recordings.py"
)
spec = importlib.util.spec_from_file_location("make_stage_4_recordings", PATH)
make = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make)


def test_is_inside():
    assert make.is_inside("outputs/main_study", "outputs/main_study")
    assert make.is_inside("outputs/main_study/modified_files", "outputs/main_study")
    assert not make.is_inside("outputs/main_study_copy", "outputs/main_study")
    assert not make.is_inside("outputs/wash_fine_tuning/modified_files", "outputs/main_study")


def test_the_folder_of_the_main_study_is_refused(capsys):
    """Neither the audio files nor the reports may go into outputs/main_study/."""
    common = ["--recordings", "x.csv", "--runs", "identity"]
    for folders in (
        ["--output-dir", "outputs/main_study/modified_files", "--reports-dir", "r"],
        ["--output-dir", "o", "--reports-dir", "outputs/main_study/reports"],
    ):
        with pytest.raises(SystemExit) as stop:
            make.parse_arguments([*common, *folders])
        assert stop.value.code == 2
    assert "never write into the folder of the main study" in capsys.readouterr().err


def test_runs_in_the_order_of_the_main_study():
    args = make.parse_arguments(
        ["--recordings", "x.csv", "--runs", "trim_both", "identity", "--output-dir", "o"]
        + ["--reports-dir", "r"]
    )
    assert args.runs == ["identity", "trim_both"]


def test_read_list_with_a_limit(tmp_path):
    """The first N recordings per label, in the order of the list; no resample value."""
    path = tmp_path / "list.csv"
    pd.DataFrame(
        {
            "dataset": ["01_asvspoof_2019"] * 4,
            "file_id": ["1", "2", "3", "4"],
            "label": ["bonafide", "spoof", "bonafide", "bonafide"],
            "path": ["a.flac", "b.flac", "c.flac", "d.flac"],
            "attack_id": ["bonafide", "A01", "bonafide", "bonafide"],
        }
    ).to_csv(path, index=False)
    recordings = make.read_list(path, 2)
    assert recordings["file_id"].tolist() == ["1", "2", "3"]
    assert recordings["resample_via_hz"].isna().all()
    assert "attack_id" not in recordings.columns


def test_read_list_refuses_a_recording_twice(tmp_path):
    path = tmp_path / "list.csv"
    pd.DataFrame(
        {"dataset": ["d", "d"], "file_id": ["1", "1"], "label": ["spoof"] * 2, "path": ["a"] * 2}
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="appears twice"):
        make.read_list(path, None)
