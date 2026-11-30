import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from audio_modifier import __version__
from audio_modifier.cli import main

SAMPLE_RATE = 16000


def write_input(path, channels=1, sample_rate=SAMPLE_RATE):
    shape = (sample_rate,) if channels == 1 else (sample_rate, channels)
    sf.write(path, np.full(shape, 0.25, dtype=np.float32), sample_rate, subtype="PCM_16")
    return path


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"audio-modifier {__version__}"


def test_cli_python_m_version():
    """python -m audio_modifier works too."""
    result = subprocess.run(
        [sys.executable, "-m", "audio_modifier", "--version"], capture_output=True, text=True
    )

    assert result.returncode == 0
    assert result.stdout.strip() == f"audio-modifier {__version__}"


def test_cli_identity(tmp_path, capsys):
    input_path = write_input(tmp_path / "in.flac")
    output_path = tmp_path / "new" / "folder" / "out.flac"

    assert main([str(input_path), str(output_path), "--identity"]) == 0
    assert output_path.is_file()
    assert "identity, flac16" in capsys.readouterr().out


def test_cli_missing_modification(tmp_path, capsys):
    input_path = write_input(tmp_path / "in.flac")

    with pytest.raises(SystemExit) as exit_info:
        main([str(input_path), str(tmp_path / "out.flac")])

    assert exit_info.value.code == 2
    assert "--identity" in capsys.readouterr().err
    assert not (tmp_path / "out.flac").exists()


def test_cli_existing_output(tmp_path, capsys):
    input_path = write_input(tmp_path / "in.flac")
    output_path = tmp_path / "out.flac"
    output_path.write_bytes(b"old")

    assert main([str(input_path), str(output_path), "--identity"]) == 1
    error = capsys.readouterr().err
    assert "already exists" in error
    assert "Traceback" not in error
    assert output_path.read_bytes() == b"old"

    assert main([str(input_path), str(output_path), "--identity", "--overwrite"]) == 0
    assert sf.info(output_path).frames == SAMPLE_RATE


def test_cli_output_equals_input(tmp_path, capsys):
    input_path = write_input(tmp_path / "in.flac")
    before = input_path.read_bytes()

    code = main([str(input_path), str(input_path), "--identity", "--overwrite"])

    assert code == 1
    assert "must not be the input" in capsys.readouterr().err
    assert input_path.read_bytes() == before


def test_cli_wrong_extension(tmp_path, capsys):
    input_path = write_input(tmp_path / "in.flac")
    output_path = tmp_path / "out.wav"

    assert main([str(input_path), str(output_path), "--identity"]) == 1
    assert "must end with .flac" in capsys.readouterr().err
    assert not output_path.exists()


def test_cli_stereo_input(tmp_path, capsys):
    input_path = write_input(tmp_path / "in.flac", channels=2)
    output_path = tmp_path / "out" / "out.flac"

    assert main([str(input_path), str(output_path), "--identity"]) == 1
    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert "channel" in error
    assert not output_path.exists()


def test_cli_44k_input(tmp_path, capsys):
    input_path = write_input(tmp_path / "in.flac", sample_rate=44100)
    output_path = tmp_path / "out.flac"

    assert main([str(input_path), str(output_path), "--identity"]) == 1
    assert "16000 Hz" in capsys.readouterr().err
    assert not output_path.exists()


def test_cli_missing_input(tmp_path, capsys):
    output_path = tmp_path / "out.flac"

    assert main([str(tmp_path / "missing.flac"), str(output_path), "--identity"]) == 1
    assert "not found" in capsys.readouterr().err
    assert not output_path.exists()


def test_cli_lossy_original(tmp_path, capsys):
    """A lossy (MP3) input with original and a .flac name: clear error (since 0.8.0 the output
    of original is MP3 again), no file; with flac16 it works."""
    input_path = tmp_path / "in.mp3"
    sf.write(input_path, np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, format="MP3")
    output_path = tmp_path / "out.flac"

    assert main([str(input_path), str(output_path), "--identity"]) == 1
    assert "must end with .mp3" in capsys.readouterr().err
    assert not output_path.exists()

    assert main([str(input_path), str(output_path), "--identity", "--output-format", "flac16"]) == 0
    assert sf.info(output_path).subtype == "PCM_16"
