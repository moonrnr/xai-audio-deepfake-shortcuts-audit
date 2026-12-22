import pytest

from main_study_runner.config import RUNS
from main_study_runner.runs.run_params import run_params


@pytest.mark.parametrize("value", [4000, 8000])
def test_run_params_resample_value_from_recording(value):
    assert run_params("resample", value) == (
        "resample",
        {"resample_via_hz": float(value)},
        "wav-float",
    )


def test_run_params_runs_1_to_5_wav_float():
    for run in ["identity", "gain_-6", "trim_both", "lowpass_3000", "resample"]:
        assert run_params(run, 8000)[2] == "wav-float"


def test_run_params_values():
    assert run_params("gain_-6", 8000) == ("gain", {"gain_db": -6.0}, "wav-float")
    assert run_params("trim_both", 8000)[1] == {"trim_position": "both"}
    assert run_params("lowpass_3000", 8000)[1] == {"lowpass_hz": 3000.0}
    assert run_params("identity", 8000)[1] == {}


@pytest.mark.parametrize(
    ("run", "codec", "bitrate"),
    [
        ("mp3_32", "mp3", 32.0),
        ("mp3_80", "mp3", 80.0),
        ("mp3_160", "mp3", 160.0),
        ("aac_24", "aac", 24.0),
        ("aac_48", "aac", 48.0),
        ("aac_96", "aac", 96.0),
    ],
)
def test_run_params_codec(run, codec, bitrate):
    assert run_params(run, 4000) == (
        "codec",
        {"codec": codec, "bitrate_kbps": bitrate},
        "original",
    )


def test_run_params_returns_a_copy():
    """Changing the returned params does not change RUNS."""
    run_params("gain_-6", 8000)[1]["gain_db"] = 0.0

    assert RUNS["gain_-6"]["params"] == {"gain_db": -6.0}


def test_run_params_unknown_run():
    with pytest.raises(ValueError, match="unknown run"):
        run_params("gain_-3", 8000)
