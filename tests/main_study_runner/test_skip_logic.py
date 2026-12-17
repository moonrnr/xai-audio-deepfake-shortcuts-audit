import csv

import pytest

from main_study_runner.resume.is_done import is_done
from main_study_runner.resume.read_ok_paths import read_ok_paths


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_read_ok_paths_report(tmp_path):
    """Only "ok" rows of the given version count."""
    path = tmp_path / "report.csv"
    write_csv(
        path,
        [
            {"program_version": "1.0.0", "status": "ok", "output_path": "a.wav"},
            {"program_version": "1.0.0", "status": "error", "output_path": "b.wav"},
            {"program_version": "0.10.0", "status": "ok", "output_path": "c.wav"},
        ],
    )

    assert read_ok_paths(path, "program_version", "1.0.0") == {"a.wav"}


def test_read_ok_paths_log_step(tmp_path):
    path = tmp_path / "log.csv"
    write_csv(
        path,
        [
            {"audio_modifier_version": "1.0.0", "step": "modify", "status": "ok",
             "output_path": "a.mp3"},
            {"audio_modifier_version": "1.0.0", "step": "decode", "status": "ok",
             "output_path": "a.wav"},
            {"audio_modifier_version": "1.0.0", "step": "decode", "status": "crash",
             "output_path": "b.wav"},
        ],
    )  # fmt: skip

    assert read_ok_paths(path, "audio_modifier_version", "1.0.0", step="decode") == {"a.wav"}


def test_read_ok_paths_missing_file(tmp_path):
    assert read_ok_paths(tmp_path / "missing.csv", "program_version", "1.0.0") == set()


def test_read_ok_paths_missing_column(tmp_path):
    path = tmp_path / "log.csv"
    write_csv(path, [{"audio_modifier_version": "1.0.0", "status": "ok", "output_path": "a"}])

    with pytest.raises(ValueError, match="missing columns"):
        read_ok_paths(path, "audio_modifier_version", "1.0.0", step="decode")


def test_is_done(tmp_path):
    done = tmp_path / "done.wav"
    done.write_bytes(b"x")
    no_row = tmp_path / "no_row.wav"
    no_row.write_bytes(b"x")
    no_file = tmp_path / "no_file.wav"
    ok_paths = {str(done), str(no_file)}

    assert is_done(done, ok_paths)
    assert not is_done(no_row, ok_paths)  # e.g. killed before the row was written
    assert not is_done(no_file, ok_paths)  # e.g. the file was deleted
