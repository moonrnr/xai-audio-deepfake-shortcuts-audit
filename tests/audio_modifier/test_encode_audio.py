import shutil

import numpy as np
import pytest

from audio_modifier.audio_io.encode_audio import encode_audio


def test_encode_audio_failure_leaves_no_file(tmp_path, monkeypatch):
    """ffmpeg fails: no output file and no temporary file are left in the folder."""
    monkeypatch.setattr(
        "audio_modifier.audio_io.encode_audio.find_ffmpeg", lambda: shutil.which("false")
    )
    waveform = np.zeros(16000, dtype=np.float32)

    with pytest.raises(RuntimeError, match="could not encode"):
        encode_audio(waveform, 16000, tmp_path / "out.flac", "flac16")
    assert list(tmp_path.iterdir()) == []


def test_encode_audio_error_with_exit_code_0(tmp_path, monkeypatch):
    """ffmpeg prints an error but exits with 0: still an error, no file left."""
    fake_ffmpeg = tmp_path / "bin" / "ffmpeg"
    fake_ffmpeg.parent.mkdir()
    fake_ffmpeg.write_text('#!/bin/sh\necho "something went wrong" >&2\nexit 0\n')
    fake_ffmpeg.chmod(0o755)
    monkeypatch.setattr(
        "audio_modifier.audio_io.encode_audio.find_ffmpeg", lambda: str(fake_ffmpeg)
    )
    output_folder = tmp_path / "out"

    with pytest.raises(RuntimeError, match="something went wrong"):
        encode_audio(np.zeros(16000, dtype=np.float32), 16000, output_folder / "a.flac", "flac16")
    assert list(output_folder.iterdir()) == []


def test_encode_audio_rejects_float64(tmp_path):
    with pytest.raises(ValueError, match="float32"):
        encode_audio(np.zeros(16000), 16000, tmp_path / "out.flac", "flac16")
    assert list(tmp_path.iterdir()) == []
