import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from report_helpers import SAMPLE_RATE, read_report, write_speech_like

from audio_modifier import __version__
from audio_modifier.config import (
    FEATURE_NAMES,
    NO_CHANGE,
    NONE,
    NOT_MEASURED,
    PARAMETER_COLUMNS,
    REPORT_COLUMNS,
    REPORT_NA_VALUES,
)
from audio_modifier.modify_file_with_report import modify_file_with_report
from xai_audio_deepfake_shortcuts_audit.features.extract_file_features import (
    extract_file_features,
)


def assert_no_empty_cell(report_path):
    header, rows = read_report(report_path)
    assert header == REPORT_COLUMNS
    for row in rows:
        assert all(value != "" for value in row.values()), row


def test_report_identity(tmp_path):
    """--identity: status ok, parameters NO_CHANGE, error/warnings NONE, before == after."""
    input_path = write_speech_like(tmp_path / "in.flac")
    report_path = tmp_path / "reports" / "report.csv"

    row = modify_file_with_report(input_path, tmp_path / "out.flac", "identity", report_path)

    header, rows = read_report(report_path)
    assert header == REPORT_COLUMNS
    assert rows == [row]
    assert row["status"] == "ok"
    assert (row["error"], row["warnings"]) == (NONE, NONE)
    assert row["program_version"] == __version__
    assert row["ffmpeg_version"] not in ("", NOT_MEASURED)
    assert (row["output_format_requested"], row["output_format"]) == ("original", "flac16")
    assert (row["input_format"], row["input_subtype"], row["sample_rate_hz"]) == (
        "FLAC",
        "PCM_16",
        "16000",
    )
    assert all(row[column] == NO_CHANGE for column in PARAMETER_COLUMNS)
    for name in FEATURE_NAMES:
        assert row[f"{name}_before"] == row[f"{name}_after"] != NOT_MEASURED, name
    assert_no_empty_cell(report_path)


def test_report_second_run_appends(tmp_path):
    input_path = write_speech_like(tmp_path / "in.flac")
    report_path = tmp_path / "report.csv"

    modify_file_with_report(input_path, tmp_path / "a.flac", "identity", report_path)
    modify_file_with_report(input_path, tmp_path / "b.flac", "identity", report_path)

    lines = report_path.read_text().splitlines()
    assert len(lines) == 3
    assert lines.count(",".join(REPORT_COLUMNS)) == 1


def test_report_features_same_as_stage_2(tmp_path):
    """Feature columns hold the values of the stage 2 functions; the report reads back with
    pandas and the documented na_values."""
    input_path = write_speech_like(tmp_path / "in.flac")
    report_path = tmp_path / "report.csv"
    modify_file_with_report(input_path, tmp_path / "out.flac", "identity", report_path)

    table = pd.read_csv(report_path, na_values=REPORT_NA_VALUES)
    stage_2 = extract_file_features(input_path)

    assert table["error"].isna().all()
    assert table["trim_position"].isna().all()
    assert table["num_samples_before"].iloc[0] == SAMPLE_RATE
    for name in FEATURE_NAMES[1:]:
        assert table[f"{name}_before"].iloc[0] == stage_2[name], name
        assert table[f"{name}_after"].iloc[0] == stage_2[name], name


def test_report_different_header(tmp_path):
    """Existing report with another header: error before any audio is processed."""
    input_path = write_speech_like(tmp_path / "in.flac")
    report_path = tmp_path / "report.csv"
    report_path.write_text("a,b\n1,2\n")

    with pytest.raises(ValueError, match="different header"):
        modify_file_with_report(input_path, tmp_path / "out.flac", "identity", report_path)
    assert not (tmp_path / "out.flac").exists()
    assert report_path.read_text() == "a,b\n1,2\n"


def test_report_unknown_parameter(tmp_path):
    input_path = write_speech_like(tmp_path / "in.flac")

    with pytest.raises(ValueError, match="unknown parameters"):
        modify_file_with_report(
            input_path, tmp_path / "out.flac", "identity", tmp_path / "r.csv", params={"x": 1}
        )
    assert not (tmp_path / "out.flac").exists()
    assert not (tmp_path / "r.csv").exists()


def test_report_existing_output(tmp_path):
    """Existing output without overwrite: error row, the old file is kept; the input passed its
    checks, so the features before are measured."""
    input_path = write_speech_like(tmp_path / "in.flac")
    output_path = tmp_path / "out.flac"
    output_path.write_bytes(b"old")
    report_path = tmp_path / "report.csv"

    row = modify_file_with_report(input_path, output_path, "identity", report_path)

    assert row["status"] == "error"
    assert "already exists" in row["error"]
    assert output_path.read_bytes() == b"old"
    assert row["num_samples_before"] == str(SAMPLE_RATE)
    assert all(row[f"{name}_after"] == NOT_MEASURED for name in FEATURE_NAMES)
    assert_no_empty_cell(report_path)


def test_report_stereo_input(tmp_path):
    """Stereo input: error row, input checks failed -> no feature measured, no audio file."""
    input_path = tmp_path / "in.flac"
    sf.write(input_path, np.zeros((SAMPLE_RATE, 2), dtype=np.float32), SAMPLE_RATE)
    report_path = tmp_path / "report.csv"

    row = modify_file_with_report(input_path, tmp_path / "out.flac", "identity", report_path)

    assert row["status"] == "error"
    assert "channel" in row["error"]
    assert row["input_format"] == "FLAC"
    assert all(
        row[f"{name}_{when}"] == NOT_MEASURED
        for name in FEATURE_NAMES
        for when in ["before", "after"]
    )
    assert not (tmp_path / "out.flac").exists()
    assert_no_empty_cell(report_path)


def test_report_missing_input(tmp_path):
    """Missing input: error row with NOT_MEASURED for everything that comes from the input."""
    report_path = tmp_path / "report.csv"

    row = modify_file_with_report(
        tmp_path / "missing.flac", tmp_path / "out.flac", "identity", report_path
    )

    assert row["status"] == "error"
    assert row["input_format"] == row["output_format"] == NOT_MEASURED
    assert_no_empty_cell(report_path)


def test_report_clipping(tmp_path):
    """WAV float input with a sample > 1 written as flac16: error row, no audio file, features
    before measured, features after NOT_MEASURED."""
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    samples[4000:8000] = 0.5
    samples[5000] = 1.5
    input_path = tmp_path / "in.wav"
    sf.write(input_path, samples, SAMPLE_RATE, subtype="FLOAT")
    report_path = tmp_path / "report.csv"

    row = modify_file_with_report(
        input_path, tmp_path / "out.flac", "identity", report_path, output_format="flac16"
    )

    assert row["status"] == "error"
    assert "largest absolute value 1.5" in row["error"]
    assert row["output_format"] == "flac16"
    assert not (tmp_path / "out.flac").exists()
    for name in FEATURE_NAMES:
        assert row[f"{name}_before"] != NOT_MEASURED, name
        assert row[f"{name}_after"] == NOT_MEASURED, name
    assert row["duration_s_before"] == "1.0"
    assert_no_empty_cell(report_path)


def test_report_measurement_error_removes_output(tmp_path, monkeypatch):
    """Measuring the output fails after it was written: error row and the file is removed."""
    input_path = write_speech_like(tmp_path / "in.flac")
    calls = []

    def failing_after_first(waveform, sample_rate, path):
        calls.append(path)
        if len(calls) > 1:
            raise ValueError("measurement failed")
        return {name: 0 for name in FEATURE_NAMES}

    monkeypatch.setattr(
        "audio_modifier.modify_file_with_report.measure_features", failing_after_first
    )

    row = modify_file_with_report(input_path, tmp_path / "out.flac", "identity", tmp_path / "r.csv")

    assert row["status"] == "error"
    assert row["error"] == "measurement failed"
    assert not (tmp_path / "out.flac").exists()


@pytest.mark.parametrize("exception", [KeyError("unexpected"), KeyboardInterrupt()])
def test_report_unexpected_measurement_error(tmp_path, monkeypatch, exception):
    """An unexpected exception while measuring the written output: it reaches the caller, the
    output file is removed and no row is written."""
    input_path = write_speech_like(tmp_path / "in.flac")
    report_path = tmp_path / "report.csv"

    def failing_for_output(waveform, sample_rate, path):
        if path == tmp_path / "out.flac":
            raise exception
        return {name: 0 for name in FEATURE_NAMES}

    monkeypatch.setattr(
        "audio_modifier.modify_file_with_report.measure_features", failing_for_output
    )

    with pytest.raises(type(exception)):
        modify_file_with_report(input_path, tmp_path / "out.flac", "identity", report_path)
    assert not (tmp_path / "out.flac").exists()
    assert not report_path.exists()


def test_report_row_write_fails_removes_output(tmp_path, monkeypatch):
    """Writing the ok row fails: the error reaches the caller and no output file is left."""
    input_path = write_speech_like(tmp_path / "in.flac")

    def failing_append(report_path, row, columns):
        raise OSError("disk full")

    monkeypatch.setattr("audio_modifier.modify_file_with_report.append_report_row", failing_append)

    with pytest.raises(OSError, match="disk full"):
        modify_file_with_report(input_path, tmp_path / "out.flac", "identity", tmp_path / "r.csv")
    assert not (tmp_path / "out.flac").exists()
