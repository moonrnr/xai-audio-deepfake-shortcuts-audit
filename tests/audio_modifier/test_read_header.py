import numpy as np
import pytest
import soundfile as sf

from audio_modifier.audio_io.read_header import read_header


def test_read_header(tmp_path):
    path = tmp_path / "a.flac"
    sf.write(path, np.zeros(24000, dtype=np.float32), 16000, subtype="PCM_24")

    assert read_header(path) == {
        "format": "FLAC",
        "subtype": "PCM_24",
        "sample_rate_hz": 16000,
        "channels": 1,
        "frames": 24000,
    }


def test_read_header_not_audio(tmp_path):
    path = tmp_path / "a.flac"
    path.write_text("not audio")

    with pytest.raises(ValueError, match="cannot read the header"):
        read_header(path)


def test_read_header_m4a(tmp_path):
    """soundfile cannot read AAC/M4A headers: the error says .m4a input is not supported."""
    path = tmp_path / "a.m4a"
    path.write_bytes(b"\x00\x00\x00\x20ftypM4A ")

    with pytest.raises(ValueError, match=r"\.m4a input is not supported \(soundfile"):
        read_header(path)


def test_read_header_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_header(tmp_path / "missing.flac")
