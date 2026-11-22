import pytest

from audio_modifier.checks.check_input import check_input


def make_header(sample_rate_hz, channels):
    return {
        "format": "FLAC",
        "subtype": "PCM_16",
        "sample_rate_hz": sample_rate_hz,
        "channels": channels,
        "frames": 16000,
    }


def test_check_input_mono_16k():
    """Mono at 16 kHz passes."""
    check_input(make_header(16000, 1), 16000, 1)


def test_check_input_stereo():
    with pytest.raises(ValueError, match="channel"):
        check_input(make_header(16000, 2), 16000, 1)


def test_check_input_44k():
    with pytest.raises(ValueError, match="44100 Hz"):
        check_input(make_header(44100, 1), 16000, 1)
