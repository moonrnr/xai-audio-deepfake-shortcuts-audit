import numpy as np
import pytest
import soundfile as sf
from lowpass_helpers import SAMPLE_RATE, STEP_HZ, white_noise
from report_helpers import read_report

from audio_modifier.cli import main
from audio_modifier.config import NO_CHANGE, NOT_MEASURED, PARAMETER_COLUMNS
from audio_modifier.modify_file import modify_file
from audio_modifier.modify_file_with_report import modify_file_with_report


def write_noise(path, subtype="PCM_16"):
    sf.write(path, white_noise(1.0), SAMPLE_RATE, subtype=subtype)
    return path


def square_wave(path, peak=0.95, subtype="FLOAT"):
    """A 200 Hz square wave: low-passing it overshoots (Gibbs), here above full scale."""
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    waveform = peak * np.sign(np.sin(2 * np.pi * 200 * time + 0.1))
    sf.write(path, waveform.astype(np.float32), SAMPLE_RATE, subtype=subtype)
    return path


def test_cli_lowpass_report(tmp_path, capsys):
    """--lowpass 3800 --report: lowpass_hz 3800.0, lowpass_design the default (since 0.6.0),
    other parameters NO_CHANGE, bandwidth after at most 3 steps above 3800 Hz, same number of
    samples."""
    report = tmp_path / "r.csv"
    code = main(
        [
            str(write_noise(tmp_path / "in.flac")),
            str(tmp_path / "out.flac"),
            "--lowpass",
            "3800",
            "--report",
            str(report),
        ]
    )

    assert code == 0
    _, rows = read_report(report)
    row = rows[0]
    assert (row["modification"], row["lowpass_hz"]) == ("lowpass", "3800.0")
    assert row["lowpass_design"] == "fir_kaiser_200"
    lowpass_columns = ("lowpass_hz", "lowpass_design")
    assert all(row[c] == NO_CHANGE for c in PARAMETER_COLUMNS if c not in lowpass_columns)
    assert float(row["bandwidth_hz_after"]) <= 3800 + 3 * STEP_HZ
    assert row["num_samples_after"] == row["num_samples_before"]


@pytest.mark.parametrize(
    "args",
    [
        ["--lowpass", "3800", "--gain", "-6"],
        ["--lowpass", "0"],
        ["--lowpass", "8000"],
        ["--lowpass", "-100"],
        ["--lowpass", "nan"],
        ["--lowpass", "3800", "--keep", "0.1"],
    ],
)
def test_cli_lowpass_argument_errors(tmp_path, capsys, args):
    with pytest.raises(SystemExit) as exit_info:
        main([str(write_noise(tmp_path / "in.flac")), str(tmp_path / "out.flac"), *args])

    assert exit_info.value.code == 2
    assert not (tmp_path / "out.flac").exists()


@pytest.mark.parametrize(
    ("name", "output_format"), [("out.flac", "flac16"), ("out.flac", "flac24")]
)
def test_lowpass_overshoot_clips(tmp_path, name, output_format):
    """The filtered square wave goes above the range of an integer format: error, no file;
    features before measured, after NOT_MEASURED."""
    row = modify_file_with_report(
        square_wave(tmp_path / "in.wav"),
        tmp_path / name,
        "lowpass",
        tmp_path / "r.csv",
        {"lowpass_hz": 3800},
        output_format,
    )

    assert row["status"] == "error"
    assert f"outside the range of {output_format}" in row["error"]
    assert f"{output_format} would cut them; use --output-format wav-float" in row["error"]
    assert row["lowpass_hz"] == "3800.0"
    assert row["bandwidth_hz_before"] != NOT_MEASURED
    assert row["bandwidth_hz_after"] == NOT_MEASURED
    assert not (tmp_path / name).exists()


def test_wav_float_no_range_check(tmp_path):
    """wav-float has no range for any modification (since 0.9.0): a WAV float input with a
    sample of 1.5 is written by identity, trim, gain 0 (peak stays 1.5), lowpass and resample."""
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    samples[4000:8000] = 0.5
    samples[5000] = 1.5
    sf.write(tmp_path / "in.wav", samples, SAMPLE_RATE, subtype="FLOAT")

    for modification, params in [
        ("identity", None),
        ("trim", {"trim_position": "both"}),
        ("gain", {"gain_db": 0}),
        ("lowpass", {"lowpass_hz": 3800}),
        ("resample", {"resample_via_hz": 8000}),
    ]:
        output_path = tmp_path / f"{modification}.wav"
        modify_file(tmp_path / "in.wav", output_path, modification, params, "wav-float")
        assert output_path.exists(), modification
    for modification in ["identity", "trim", "gain"]:
        assert sf.read(tmp_path / f"{modification}.wav", dtype="float32")[0].max() == 1.5


@pytest.mark.parametrize(
    ("name", "output_format", "error"),
    [
        ("out.wav", "wav-float", None),
        ("out.flac", "flac16", "flac16"),
        ("out.flac", "flac24", "flac24"),
    ],
)
def test_lowpass_above_one_by_format(tmp_path, name, output_format, error):
    """Input peak 1.2: wav-float is written with a peak above 1; flac16 and flac24 give the range
    error and no file."""
    row = modify_file_with_report(
        square_wave(tmp_path / "in.wav", peak=1.2),
        tmp_path / name,
        "lowpass",
        tmp_path / "r.csv",
        {"lowpass_hz": 3800},
        output_format,
    )

    if error is None:
        assert row["status"] == "ok"
        assert np.abs(sf.read(tmp_path / name, dtype="float32")[0]).max() > 1
    else:
        assert row["status"] == "error"
        assert f"outside the range of {error}" in row["error"]
        assert not (tmp_path / name).exists()
