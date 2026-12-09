import numpy as np
import pytest
import soundfile as sf
from lowpass_helpers import SAMPLE_RATE, white_noise
from report_helpers import read_report

from audio_modifier.cli import main
from audio_modifier.config import NO_CHANGE, NOT_MEASURED, PARAMETER_COLUMNS
from audio_modifier.modify_file_with_report import modify_file_with_report


@pytest.fixture
def noise_file(tmp_path):
    path = tmp_path / "in.flac"
    sf.write(path, white_noise(1.0), SAMPLE_RATE, subtype="PCM_16")
    return path


def test_cli_resample_report(tmp_path, noise_file, capsys):
    """--resample-via 8000 --report: resample_via_hz 8000.0, other parameters NO_CHANGE,
    bandwidth after at most 4000 Hz, same number of samples."""
    report = tmp_path / "r.csv"
    args = [str(noise_file), str(tmp_path / "out.flac"), "--resample-via", "8000"]
    assert main([*args, "--report", str(report)]) == 0

    _, rows = read_report(report)
    row = rows[0]
    assert (row["status"], row["modification"], row["resample_via_hz"]) == (
        "ok",
        "resample",
        "8000.0",
    )
    assert all(row[c] == NO_CHANGE for c in PARAMETER_COLUMNS if c != "resample_via_hz")
    assert float(row["bandwidth_hz_after"]) <= 4000
    assert row["num_samples_after"] == row["num_samples_before"]


@pytest.mark.parametrize("value", ["0", "16000", "20000", "8000.5", "nan", "-8000"])
def test_cli_resample_argument_errors(tmp_path, noise_file, capsys, value):
    with pytest.raises(SystemExit) as exit_info:
        main([str(noise_file), str(tmp_path / "out.flac"), f"--resample-via={value}"])

    assert exit_info.value.code == 2
    assert not (tmp_path / "out.flac").exists()


def test_cli_resample_with_other_modification(tmp_path, noise_file, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(
            [str(noise_file), str(tmp_path / "out.flac"), "--resample-via", "8000", "--gain", "-6"]
        )
    assert exit_info.value.code == 2


def test_bad_rate_from_python_is_an_error_row(tmp_path, noise_file):
    row = modify_file_with_report(
        noise_file,
        tmp_path / "out.flac",
        "resample",
        tmp_path / "r.csv",
        {"resample_via_hz": 8000.5},
    )

    assert row["status"] == "error"
    assert "resample_via_hz must be a whole number" in row["error"]
    assert row["resample_via_hz"] == "8000.5"
    assert not (tmp_path / "out.flac").exists()


@pytest.mark.parametrize(
    ("name", "output_format"), [("out.flac", "flac16"), ("out.flac", "flac24")]
)
def test_resample_overshoot_clips(tmp_path, name, output_format):
    """A square wave at 0.95 goes above 1 after resampling (about 1.11): error and no file for
    an integer format."""
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    square = 0.95 * np.sign(np.sin(2 * np.pi * 200 * time + 0.1))
    sf.write(tmp_path / "in.wav", square.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
    row = modify_file_with_report(
        tmp_path / "in.wav",
        tmp_path / name,
        "resample",
        tmp_path / "r.csv",
        {"resample_via_hz": 8000},
        output_format,
    )

    assert row["status"] == "error"
    assert f"outside the range of {output_format}" in row["error"]
    assert row["bandwidth_hz_before"] != NOT_MEASURED
    assert row["bandwidth_hz_after"] == NOT_MEASURED
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize(
    ("name", "output_format", "error"),
    [
        ("out.wav", "wav-float", None),
        ("out.flac", "flac16", "flac16"),
        ("out.flac", "flac24", "flac24"),
    ],
)
def test_resample_above_one_by_format(tmp_path, name, output_format, error):
    """Input peak 1.2: wav-float is written with a peak above 1 (no range since 0.9.0); flac16
    and flac24 give the range error and no file."""
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    square = 1.2 * np.sign(np.sin(2 * np.pi * 200 * time + 0.1))
    sf.write(tmp_path / "in.wav", square.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
    row = modify_file_with_report(
        tmp_path / "in.wav",
        tmp_path / name,
        "resample",
        tmp_path / "r.csv",
        {"resample_via_hz": 8000},
        output_format,
    )

    if error is None:
        assert row["status"] == "ok"
        assert np.abs(sf.read(tmp_path / name, dtype="float32")[0]).max() > 1
    else:
        assert row["status"] == "error"
        assert f"outside the range of {error}" in row["error"]
        assert not (tmp_path / name).exists()


def test_int_rate_becomes_float(tmp_path, noise_file):
    """An int from Python is written as a float, like lowpass_hz."""
    row = modify_file_with_report(
        noise_file,
        tmp_path / "out.flac",
        "resample",
        tmp_path / "r.csv",
        {"resample_via_hz": 12000},
    )
    assert (row["status"], row["resample_via_hz"]) == ("ok", "12000.0")
