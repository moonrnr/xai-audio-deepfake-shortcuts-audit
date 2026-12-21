import numpy as np
import pytest
import soundfile as sf

from main_study_scorer.audio.fit_length import fit_length
from main_study_scorer.audio.read_audio import read_audio


def authors_pad(x, max_len=64600):
    """pad() of clovaai/aasist data_utils.py l. 39-46, copied without change."""
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    # need to pad
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


def rawnet2_pad(x, max_len=64600):
    """pad() of asvspoof-challenge/2021 LA/Baseline-RawNet2/data_utils.py l. 42-49 (used by
    DF/Baseline-RawNet2 through a symlink), copied without change of the code (only the
    trailing tab removed and spaces added by ruff format)."""
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    # need to pad
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


def ssl_pad(x, max_len=64600):
    """pad() of TakHemlata/SSL_Anti-spoofing data_utils_SSL.py l. 47-54, copied without change
    of the code (only the trailing tab removed and spaces added by ruff format)."""
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    # need to pad
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


@pytest.mark.parametrize("length", [1, 7, 1040, 16000, 32300, 64599, 64600, 200000])
def test_original_equals_ssl_pad(length):
    """wav2vec 2.0 + AASIST uses the same pad() as AASIST, so fit_length is reused (input_samples
    64,600, data_utils_SSL.py l. 92)."""
    waveform = np.arange(1, length + 1, dtype=np.float32)

    result = fit_length(waveform, "original", 64600)

    np.testing.assert_array_equal(result, ssl_pad(waveform))


@pytest.mark.parametrize("length", [1, 7, 16000, 32300, 64599, 64600, 200000])
def test_original_equals_rawnet2_pad(length):
    """RawNet2 uses the same pad() as AASIST, so fit_length is reused (input_samples 64,600)."""
    waveform = np.arange(1, length + 1, dtype=np.float32)

    result = fit_length(waveform, "original", 64600)

    np.testing.assert_array_equal(result, rawnet2_pad(waveform))


@pytest.mark.parametrize("length", [1, 7, 16000, 32299, 32300, 32301, 64599])
def test_original_short_equals_authors_pad(length):
    waveform = np.arange(1, length + 1, dtype=np.float32)

    result = fit_length(waveform, "original", 64600)

    assert result.shape == (64600,)
    np.testing.assert_array_equal(result, authors_pad(waveform))


@pytest.mark.parametrize("length", [64600, 64601, 200000])
def test_original_long_keeps_the_first_samples(length):
    waveform = np.arange(length, dtype=np.float32)

    result = fit_length(waveform, "original", 64600)

    np.testing.assert_array_equal(result, waveform[:64600])
    np.testing.assert_array_equal(result, authors_pad(waveform))


@pytest.mark.parametrize("length", [5, 64600, 200000])
def test_full_keeps_the_whole_recording(length):
    waveform = np.arange(length, dtype=np.float32)

    np.testing.assert_array_equal(fit_length(waveform, "full", 64600), waveform)


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown mode"):
        fit_length(np.zeros(10, dtype=np.float32), "half", 64600)


def test_read_audio_float_wav(tmp_path):
    """WAV float is read as it is, also above 1.0 (no clipping, no normalisation)."""
    path = tmp_path / "a.wav"
    samples = np.array([0.5, -0.25, 1.21, 0.0], dtype=np.float32)
    sf.write(path, samples, 16000, subtype="FLOAT")

    result = read_audio(path)

    assert result.dtype == np.float32
    assert result.ndim == 1
    np.testing.assert_array_equal(result, samples)


def test_read_audio_other_rate_raises(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros(100, dtype=np.float32), 8000, subtype="FLOAT")

    with pytest.raises(ValueError, match="16000 Hz"):
        read_audio(path)


def test_read_audio_stereo_raises(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros((100, 2), dtype=np.float32), 16000, subtype="FLOAT")

    with pytest.raises(ValueError, match="mono"):
        read_audio(path)


def test_read_audio_empty_raises(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros(0, dtype=np.float32), 16000, subtype="FLOAT")

    with pytest.raises(ValueError, match="no samples"):
        read_audio(path)
