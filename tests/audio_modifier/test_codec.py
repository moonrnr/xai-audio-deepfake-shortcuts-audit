import hashlib

import numpy as np
import pytest
from codec_helpers import (
    CODEC_RUNS,
    SAMPLE_RATE,
    burst_in_silence,
    lag_samples,
    mp3_length,
    run_codec,
)
from lowpass_helpers import white_noise

from audio_modifier.modifications.codec.apply_codec import apply_codec
from audio_modifier.modifications.codec.validate_codec_params import validate_codec_params
from xai_audio_deepfake_shortcuts_audit.features.measure_bandwidth import measure_bandwidth

# measured bandwidth of white_noise(1.0) after the codec (ffmpeg 9.0 of imageio-ffmpeg, see
# CHANGELOG 0.8.0): it does not depend on the bitrate for white noise - libmp3lame cuts at
# 7400 Hz at every rate, ffmpeg's aac keeps the full band (8000 Hz) at every rate
NOISE_BANDWIDTH = {
    ("mp3", 32): 7400.0,
    ("mp3", 80): 7400.0,
    ("mp3", 160): 7400.0,
    ("aac", 24): 8000.0,
    ("aac", 48): 8000.0,
    ("aac", 96): 8000.0,
}

LENGTHS = [8000, 16001, 24007, 48000] + [122 * 576 + r for r in [0, 1, 12, 46, 47, 575]]


@pytest.mark.parametrize(("codec", "bitrate"), CODEC_RUNS)
@pytest.mark.parametrize("length", LENGTHS)
def test_length(tmp_path, codec, bitrate, length):
    """What the codec gives (pinned, not corrected): AAC the same number of samples; MP3 47 - r
    extra samples at the end when r = length mod 576 is 1 to 46 (e.g. 70284 -> 70319),
    otherwise the same. The start stays aligned (test_no_time_shift)."""
    decoded, _ = run_codec(tmp_path, np.resize(burst_in_silence(), length), codec, bitrate)
    expected = mp3_length(length) if codec == "mp3" else length
    assert decoded.size == expected


@pytest.mark.parametrize(("codec", "bitrate"), CODEC_RUNS)
@pytest.mark.parametrize("length", [48000, 122 * 576 + 12])
def test_no_time_shift(tmp_path, codec, bitrate, length):
    """A noise burst in the middle is not moved (cross-correlation lag 0), also when MP3 adds
    samples at the end."""
    waveform = burst_in_silence(length)
    decoded, _ = run_codec(tmp_path, waveform, codec, bitrate)
    assert lag_samples(waveform, decoded[: waveform.size]) == 0


@pytest.mark.parametrize(("codec", "bitrate"), CODEC_RUNS)
def test_noise_bandwidth(tmp_path, codec, bitrate):
    """Measured bandwidth of white noise per codec and bitrate (pinned)."""
    decoded, _ = run_codec(tmp_path, white_noise(1.0), codec, bitrate)
    bandwidth = measure_bandwidth(decoded, SAMPLE_RATE, 50.0, 25.0, 10.0)["bandwidth_hz"]
    assert bandwidth == NOISE_BANDWIDTH[(codec, bitrate)]


@pytest.mark.parametrize("codec", ["mp3", "aac"])
def test_lower_bitrate_not_wider(codec):
    """A lower bitrate never gives a wider measured bandwidth (white noise: equal)."""
    rates = sorted(bitrate for name, bitrate in CODEC_RUNS if name == codec)
    widths = [NOISE_BANDWIDTH[(codec, bitrate)] for bitrate in rates]
    assert widths == sorted(widths)


@pytest.mark.parametrize(("codec", "bitrate"), CODEC_RUNS)
def test_deterministic(tmp_path, codec, bitrate):
    """The same input twice gives byte-identical .mp3 / .m4a files."""
    waveform = burst_in_silence(16000)
    _, first = run_codec(tmp_path, waveform, codec, bitrate, name="a")
    _, second = run_codec(tmp_path, waveform, codec, bitrate, name="b")
    assert hashlib.md5(first.read_bytes()).digest() == hashlib.md5(second.read_bytes()).digest()


@pytest.mark.parametrize("frequency", [440, 1000, 3000])
@pytest.mark.parametrize(
    ("codec", "bitrate", "expected_db"),
    [("mp3", 32, -0.445), ("mp3", 160, -0.445), ("aac", 48, 0.0)],
)
def test_level_of_a_tone(tmp_path, frequency, codec, bitrate, expected_db):
    """KNOWN PROBLEM (documented, not compensated): ffmpeg's libmp3lame encoding scales the
    signal by 0.95 (-0.445 dB) at every bitrate and frequency; AAC keeps the level (within
    0.01 dB). Measured on the middle second of a 2 s tone at 0.3."""
    time = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * frequency * time)).astype(np.float32)
    decoded, _ = run_codec(tmp_path, tone, codec, bitrate)
    middle = slice(SAMPLE_RATE // 2, 3 * SAMPLE_RATE // 2)
    change_db = 20 * np.log10(np.std(decoded[middle]) / np.std(tone[middle]))
    assert abs(change_db - expected_db) < 0.01


def test_apply_codec_keeps_the_samples():
    """The modification only checks the settings; the codec is applied when the file is
    written."""
    waveform = white_noise(0.1)
    assert apply_codec(waveform, SAMPLE_RATE, "aac", 48) is waveform


@pytest.mark.parametrize(
    ("codec", "bitrate", "message"),
    [
        ("mp3", 50, "only the bitrates"),
        ("mp3", 32.5, "whole number"),
        ("mp3", 192, "only the bitrates"),
        ("aac", 4, "8 to 96"),
        ("aac", 128, "8 to 96"),
        ("aac", float("nan"), "whole number"),
        ("opus", 32, "unknown codec"),
    ],
)
def test_bad_settings(codec, bitrate, message):
    with pytest.raises(ValueError, match=message):
        validate_codec_params(codec, bitrate)
    with pytest.raises(ValueError, match=message):
        apply_codec(white_noise(0.1), SAMPLE_RATE, codec, bitrate)


@pytest.mark.parametrize("bitrate", [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160])
def test_every_mp3_bitrate_runs(tmp_path, bitrate):
    """Every allowed MP3 bitrate encodes without an ffmpeg message (8000 = 13 * 576 + 512)."""
    decoded, _ = run_codec(tmp_path, white_noise(0.5), "mp3", bitrate)
    assert decoded.size == 8000


@pytest.mark.parametrize("bitrate", [8, 9, 50, 95, 96])
def test_aac_range_edges_run(tmp_path, bitrate):
    """The edges and a few values of the AAC range encode without an ffmpeg message."""
    decoded, _ = run_codec(tmp_path, white_noise(0.5), "aac", bitrate)
    assert decoded.size == 8000
