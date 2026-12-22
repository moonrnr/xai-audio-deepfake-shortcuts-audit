import numpy as np
import pytest
import soundfile as sf

from main_study_scorer.audio.fit_length import fit_length
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio
from main_study_scorer.audio.sonics_crop_or_pad import sonics_crop_or_pad
from main_study_scorer.audio.sonics_std_normalize import sonics_std_normalize
from main_study_scorer.config import MODELS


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


def sonics_authors_crop_or_pad(audio, max_len, random_sampling=True):
    """AudioDataset.crop_or_pad of awsaf49/sonics sonics/utils/dataset.py l. 38-60, copied
    without change of the code (only `self` removed; the random branch is not used here)."""
    audio_len = audio.shape[0]
    if random_sampling:
        diff_len = abs(max_len - audio_len)
        if audio_len < max_len:
            pad1 = np.random.randint(0, diff_len)
            pad2 = diff_len - pad1
            audio = np.pad(audio, (pad1, pad2), mode="constant")
        elif audio_len > max_len:
            idx = np.random.randint(0, diff_len)
            audio = audio[idx : (idx + max_len)]
    else:
        if audio_len < max_len:
            audio = np.pad(audio, (0, max_len - audio_len), mode="constant")
        elif audio_len > max_len:
            # Crop from the beginning
            # audio = audio[:max_len]

            # Crop from 3/4 of the audio
            # eq: l = (3x + t + x) => idx = 3x = (l - t) / 4 * 3
            idx = int((audio_len - max_len) / 4 * 3)
            audio = audio[idx : (idx + max_len)]
    return audio


def sonics_authors_input(audio, max_len):
    """The evaluation path of AudioDataset.__getitem__ (dataset.py l. 73-76, skip_time off,
    normalize="std"), on a copy because the authors divide in place."""
    audio = sonics_authors_crop_or_pad(audio.copy(), max_len, random_sampling=False)
    audio /= np.maximum(np.std(audio), 1e-6)
    return audio


SONICS_LENGTHS = [
    (80000, 1),
    (80000, 7),
    (80000, 79999),
    (80000, 80000),
    (80000, 80001),
    (80000, 361920),  # shortest recording of trim_both (runner report)
    (80000, 524971),  # shortest recording of the other runs
    (80000, 3840000),  # longest recording
    (1920000, 361920),
    (1920000, 1919999),
    (1920000, 1920000),
    (1920000, 1920001),
    (1920000, 3840000),
]


@pytest.mark.parametrize(("max_len", "length"), SONICS_LENGTHS)
def test_sonics_input_equals_the_authors_code(max_len, length):
    """crop_or_pad + std division bit for bit as the authors' code, float32 kept."""
    waveform = np.random.default_rng(length).standard_normal(length).astype(np.float32) * 0.1

    result = sonics_std_normalize(sonics_crop_or_pad(waveform, max_len))

    expected = sonics_authors_input(waveform, max_len)
    assert result.dtype == np.float32
    assert result.shape == (max_len,)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(("max_len", "length"), SONICS_LENGTHS)
def test_sonics_crop_or_pad_equals_the_authors_code(max_len, length):
    waveform = np.arange(1, length + 1, dtype=np.float32)

    result = sonics_crop_or_pad(waveform, max_len)

    expected = sonics_authors_crop_or_pad(waveform, max_len, random_sampling=False)
    np.testing.assert_array_equal(result, expected)


def test_sonics_crop_starts_at_three_quarters_of_the_surplus():
    waveform = np.arange(180000, dtype=np.float32)  # surplus 100,000 -> start 75,000

    result = sonics_crop_or_pad(waveform, 80000)

    assert result[0] == 75000
    assert result[-1] == 154999


def test_sonics_short_input_is_zero_padded_at_the_end():
    result = sonics_crop_or_pad(np.ones(3, dtype=np.float32), 6)

    np.testing.assert_array_equal(result, [1, 1, 1, 0, 0, 0])


@pytest.mark.parametrize("length", [79999, 80000, 80001, 200000])
def test_sonics_input_does_not_change_the_recording(length):
    """The authors divide in place; here the recording read by the scorer stays unchanged, also
    when the crop is a view of it (equal or longer)."""
    waveform = np.random.default_rng(1).standard_normal(length).astype(np.float32)
    before = waveform.copy()

    sonics_std_normalize(sonics_crop_or_pad(waveform, 80000))

    np.testing.assert_array_equal(waveform, before)


def test_sonics_std_normalize_silence_stays_zero():
    result = sonics_std_normalize(np.zeros(100, dtype=np.float32))

    np.testing.assert_array_equal(result, np.zeros(100, dtype=np.float32))


@pytest.mark.parametrize("name", ["aasist", "rawnet2", "wav2vec_la", "wav2vec_df"])
@pytest.mark.parametrize("length", [7, 64600, 200000])
@pytest.mark.parametrize("mode", ["original", "full"])
def test_prepare_input_speech_models_unchanged(name, length, mode):
    """The speech models get exactly fit_length with their input length, as in 0.4.0."""
    waveform = np.arange(1, length + 1, dtype=np.float32)

    result = prepare_input(waveform, mode, name)

    np.testing.assert_array_equal(result, fit_length(waveform, mode, 64600))


@pytest.mark.parametrize(("name", "max_len"), [("sonics_5s", 80000), ("sonics_120s", 1920000)])
def test_prepare_input_sonics(name, max_len):
    waveform = np.random.default_rng(2).standard_normal(1000000).astype(np.float32)

    result = prepare_input(waveform, "original", name)

    assert MODELS[name]["input_samples"] == max_len
    np.testing.assert_array_equal(result, sonics_authors_input(waveform, max_len))


def test_prepare_input_sonics_has_no_full_mode():
    with pytest.raises(ValueError, match="sonics_5s has no mode full"):
        prepare_input(np.zeros(10, dtype=np.float32), "full", "sonics_5s")
