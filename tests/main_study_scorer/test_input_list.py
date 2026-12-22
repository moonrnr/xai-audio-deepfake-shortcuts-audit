import csv

import pandas as pd
import pytest

from main_study_scorer.inputs.build_input_list import build_input_list

PREFIX = "outputs/main_study/modified_files/01_asvspoof_2019"


def write_report(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["status", "input_path", "output_path"])
        writer.writeheader()
        for status, output_path in rows:
            writer.writerow({"status": status, "input_path": "in.flac", "output_path": output_path})


def recordings():
    return pd.DataFrame(
        {
            "dataset": ["01_asvspoof_2019", "01_asvspoof_2019", "02_asvspoof_2021_la"],
            "file_id": ["B", "A", "A"],
            "label": ["bonafide", "spoof", "bonafide"],
        }
    )


def test_ok_rows_codec_paths_labels_and_order(tmp_path):
    """Only ok rows; codec runs get the decoded .wav; labels from the list of this dataset;
    order: runs of RUNS (identity first), then the order of the list (B before A)."""
    report = tmp_path / "report.csv"
    write_report(
        report,
        [
            ("ok", f"{PREFIX}/mp3_32/A.mp3"),
            ("ok", f"{PREFIX}/identity/A.wav"),
            ("error", f"{PREFIX}/gain_-6/A.wav"),
            ("ok", f"{PREFIX}/identity/B.wav"),
            ("ok", f"{PREFIX}/aac_24/B.m4a"),
        ],
    )

    rows = build_input_list(report, recordings(), "01_asvspoof_2019")

    assert list(rows.columns) == ["dataset", "run", "file_id", "label", "path"]
    assert rows[["run", "file_id", "label"]].values.tolist() == [
        ["identity", "B", "bonafide"],
        ["identity", "A", "spoof"],
        ["mp3_32", "A", "spoof"],
        ["aac_24", "B", "bonafide"],
    ]
    assert rows["path"].tolist() == [
        f"{PREFIX}/identity/B.wav",
        f"{PREFIX}/identity/A.wav",
        f"{PREFIX}/mp3_32/A.wav",
        f"{PREFIX}/aac_24/B.wav",
    ]
    assert set(rows["dataset"]) == {"01_asvspoof_2019"}


def test_missing_label_raises(tmp_path):
    report = tmp_path / "report.csv"
    write_report(report, [("ok", f"{PREFIX}/identity/C.wav")])

    with pytest.raises(ValueError, match="not in the list"):
        build_input_list(report, recordings(), "01_asvspoof_2019")


def test_unknown_run_raises(tmp_path):
    report = tmp_path / "report.csv"
    write_report(report, [("ok", f"{PREFIX}/highpass/A.wav")])

    with pytest.raises(ValueError, match="unknown runs"):
        build_input_list(report, recordings(), "01_asvspoof_2019")


def test_two_ok_rows_raise(tmp_path):
    report = tmp_path / "report.csv"
    write_report(report, [("ok", f"{PREFIX}/identity/A.wav"), ("ok", f"{PREFIX}/identity/A.wav")])

    with pytest.raises(ValueError, match="two ok rows"):
        build_input_list(report, recordings(), "01_asvspoof_2019")


def test_missing_report_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_input_list(tmp_path / "missing.csv", recordings(), "01_asvspoof_2019")


def test_file_ids_stay_text(tmp_path):
    """In-the-Wild file ids are numbers; they must stay text (e.g. no 0123 -> 123)."""
    report = tmp_path / "report.csv"
    prefix = "outputs/main_study/modified_files/04_in_the_wild"
    write_report(report, [("ok", f"{prefix}/identity/0123.wav")])
    list_ = pd.DataFrame({"dataset": ["04_in_the_wild"], "file_id": ["0123"], "label": ["spoof"]})

    rows = build_input_list(report, list_, "04_in_the_wild")

    assert rows["file_id"].tolist() == ["0123"]
