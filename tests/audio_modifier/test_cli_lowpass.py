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
    ("name", "output_format"), [("out.flac", "flac16"), ("out.wav", "wav-float")]
)
def test_lowpass_overshoot_clips(tmp_path, name, output_format):
    """The filtered square wave goes above full scale: error, no file - also with wav-float
    (full scale applies to every modification that changes sample values); features before
    measured, after NOT_MEASURED."""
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
    assert "lower the level" in row["error"]
    assert row["lowpass_hz"] == "3800.0"
    assert row["bandwidth_hz_before"] != NOT_MEASURED
    assert row["bandwidth_hz_after"] == NOT_MEASURED
    assert not (tmp_path / name).exists()


def test_full_scale_only_for_value_changing(tmp_path):
    """identity and trim only copy or cut samples: a WAV float input above 1 is written with
    wav-float as before; gain keeps its own message."""
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    samples[4000:8000] = 0.5
    samples[5000] = 1.5
    sf.write(tmp_path / "in.wav", samples, SAMPLE_RATE, subtype="FLOAT")

    modify_file(tmp_path / "in.wav", tmp_path / "identity.wav", "identity", None, "wav-float")
    modify_file(
        tmp_path / "in.wav", tmp_path / "trim.wav", "trim", {"trim_position": "both"}, "wav-float"
    )
    assert sf.read(tmp_path / "identity.wav", dtype="float32")[0].max() == 1.5
    assert sf.read(tmp_path / "trim.wav", dtype="float32")[0].max() == 1.5
    with pytest.raises(ValueError, match=r"gain \+0.0 dB would clip \(wav-float\)"):
        modify_file(tmp_path / "in.wav", tmp_path / "gain.wav", "gain", {"gain_db": 0}, "wav-float")
