import hashlib

import numpy as np
import pytest
import soundfile as sf
from lowpass_helpers import SAMPLE_RATE, white_noise
from report_helpers import read_report

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.audio_io.encode_audio import encode_audio
from audio_modifier.cli import main
from audio_modifier.config import DEFAULT_LOWPASS_DESIGN, LOWPASS_DESIGNS, NO_CHANGE
from audio_modifier.modifications.lowpass.limit_bandwidth import limit_bandwidth
from audio_modifier.modifications.lowpass.resolve_lowpass_design import resolve_lowpass_design
from audio_modifier.modify_file_with_report import modify_file_with_report

# the only design of 0.5.1 (LOWPASS_DESIGN), written out so a change of the default is seen
DESIGN_0_5_1 = {"type": "fir_kaiser", "stop_atten_db": 80.0, "transition_hz": 200.0}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


@pytest.fixture
def noise_file(tmp_path):
    path = tmp_path / "in.flac"
    sf.write(path, white_noise(1.0), SAMPLE_RATE, subtype="PCM_16")
    return path


def test_default_is_the_0_5_1_filter(tmp_path, noise_file, capsys):
    """--lowpass 3800 without --lowpass-design: the same samples as the 0.5.1 design and the
    same file as --lowpass-design fir_kaiser_200; the report names the default."""
    default = tmp_path / "default.flac"
    named = tmp_path / "named.flac"
    reference = tmp_path / "reference.flac"
    report = tmp_path / "r.csv"
    assert main([str(noise_file), str(default), "--lowpass", "3800", "--report", str(report)]) == 0
    args = [str(noise_file), str(named), "--lowpass", "3800", "--lowpass-design", "fir_kaiser_200"]
    assert main(args) == 0
    waveform = decode_audio(noise_file)
    encode_audio(
        limit_bandwidth(waveform, SAMPLE_RATE, 3800.0, DESIGN_0_5_1),
        SAMPLE_RATE,
        reference,
        "flac16",
    )

    assert DEFAULT_LOWPASS_DESIGN == "fir_kaiser_200"
    assert LOWPASS_DESIGNS[DEFAULT_LOWPASS_DESIGN] == DESIGN_0_5_1
    assert md5(default) == md5(named) == md5(reference)
    _, rows = read_report(report)
    assert rows[0]["lowpass_design"] == "fir_kaiser_200"


@pytest.mark.parametrize("name", list(LOWPASS_DESIGNS))
def test_every_named_design(tmp_path, noise_file, capsys, name):
    """Every named design runs with --lowpass 3800 and is written to the report; the samples
    are those of limit_bandwidth with its design dictionary."""
    output = tmp_path / "out.flac"
    report = tmp_path / "r.csv"
    args = [str(noise_file), str(output), "--lowpass", "3800", "--lowpass-design", name]
    assert main([*args, "--report", str(report)]) == 0

    _, rows = read_report(report)
    assert (rows[0]["status"], rows[0]["lowpass_design"]) == ("ok", name)
    reference = tmp_path / "reference.flac"
    filtered = limit_bandwidth(decode_audio(noise_file), SAMPLE_RATE, 3800.0, LOWPASS_DESIGNS[name])
    encode_audio(filtered, SAMPLE_RATE, reference, "flac16")
    assert np.array_equal(decode_audio(output), decode_audio(reference))


@pytest.mark.parametrize(
    "args",
    [
        ["--lowpass-design", "butterworth_8"],
        ["--gain", "-6", "--lowpass-design", "butterworth_8"],
        ["--lowpass", "3800", "--lowpass-design", "nope"],
    ],
)
def test_lowpass_design_argument_errors(tmp_path, noise_file, capsys, args):
    """--lowpass-design without --lowpass, or an unknown name: exit 2, no file."""
    with pytest.raises(SystemExit) as exit_info:
        main([str(noise_file), str(tmp_path / "out.flac"), *args])

    assert exit_info.value.code == 2
    assert not (tmp_path / "out.flac").exists()


def test_unknown_design_from_python(tmp_path, noise_file):
    """An unknown name from Python: an error row that names the designs, no file."""
    row = modify_file_with_report(
        noise_file,
        tmp_path / "out.flac",
        "lowpass",
        tmp_path / "r.csv",
        {"lowpass_hz": 3800, "lowpass_design": "nope"},
    )

    assert row["status"] == "error"
    assert "unknown lowpass design 'nope'" in row["error"]
    assert "fir_kaiser_200" in row["error"]
    assert row["lowpass_design"] == "nope"
    assert not (tmp_path / "out.flac").exists()


@pytest.mark.parametrize("name", [None, 3, {"type": "fir_kaiser"}, "FIR_KAISER_200"])
def test_resolve_lowpass_design_refuses(name):
    """Only the names of LOWPASS_DESIGNS are accepted (no dictionary, no other case)."""
    with pytest.raises(ValueError, match="unknown lowpass design"):
        resolve_lowpass_design(name)


@pytest.mark.parametrize(
    ("args", "modification"),
    [(["--gain", "-6"], "gain"), (["--trim", "both"], "trim"), (["--identity"], "identity")],
)
def test_other_modifications_no_change(tmp_path, noise_file, capsys, args, modification):
    """Other modifications write lowpass_design NO_CHANGE."""
    report = tmp_path / "r.csv"
    assert main([str(noise_file), str(tmp_path / "out.flac"), *args, "--report", str(report)]) == 0

    _, rows = read_report(report)
    assert rows[0]["modification"] == modification
    assert rows[0]["lowpass_design"] == NO_CHANGE
