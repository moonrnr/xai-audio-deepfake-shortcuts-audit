import numpy as np
import pytest
import soundfile as sf

from audio_modifier.checks.check_waveform import check_waveform
from audio_modifier.config import OUTPUT_FORMATS, PCM_16_RANGE, PCM_24_RANGE
from audio_modifier.modify_file import MODIFICATIONS, modify_file


def test_check_waveform_limits_pass():
    """The extreme values of each format are stored without clipping."""
    check_waveform(np.array([-1.0, 0.0, 32767 / 32768], dtype=np.float32), PCM_16_RANGE, "flac16")
    check_waveform(np.array([-1.0, (2**23 - 1) / 2**23], dtype=np.float32), PCM_24_RANGE, "flac24")
    check_waveform(np.array([-3.0, 1e30], dtype=np.float32), None, "wav-float")


@pytest.mark.parametrize(
    ("value", "value_range", "output_format"),
    [
        (1.0, PCM_16_RANGE, "flac16"),
        (np.nextafter(np.float32(-1), np.float32(-2)), PCM_16_RANGE, "flac16"),
        (1.0, PCM_24_RANGE, "flac24"),
        (32767.5 / 32768, PCM_16_RANGE, "wav16"),
    ],
)
def test_check_waveform_outside_range(value, value_range, output_format):
    waveform = np.array([0.0, value, 0.5], dtype=np.float32)

    with pytest.raises(ValueError, match=f"range of {output_format}.*largest absolute value"):
        check_waveform(waveform, value_range, output_format)


def test_range_error_message():
    """The range error of an integer format says that the format would cut the values and
    suggests wav-float."""
    waveform = np.array([0.0, 1.5], dtype=np.float32)

    with pytest.raises(ValueError) as error:
        check_waveform(waveform, PCM_16_RANGE, "flac16")

    assert str(error.value).endswith(
        "(largest absolute value 1.5): flac16 would cut them; use --output-format wav-float"
    )


@pytest.mark.parametrize("output_format", ["wav-float", "mp3", "aac"])
def test_formats_without_range(output_format):
    """wav-float, mp3 and aac have no range (notebook 11g): 1.5 passes, NaN is still refused."""
    value_range = OUTPUT_FORMATS[output_format]["range"]
    assert value_range is None

    check_waveform(np.array([0.0, 1.5, -1.5], dtype=np.float32), value_range, output_format)
    with pytest.raises(ValueError, match="not finite"):
        check_waveform(np.array([0.0, np.nan], dtype=np.float32), value_range, output_format)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_check_waveform_not_finite(value):
    """Not finite values fail for every output format, also for float output."""
    waveform = np.array([0.0, value], dtype=np.float32)

    with pytest.raises(ValueError, match="not finite"):
        check_waveform(waveform, None, "wav-float")


@pytest.mark.parametrize(
    "waveform",
    [np.zeros(4), np.zeros((4, 2), dtype=np.float32), np.zeros(0, dtype=np.float32), [0.0]],
)
def test_check_waveform_wrong_array(waveform):
    with pytest.raises(ValueError, match="expected"):
        check_waveform(waveform, None, "wav-float")


def test_modify_file_nan(tmp_path, monkeypatch):
    """A modification that returns NaN: error, no output file."""
    path = tmp_path / "in.flac"
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    monkeypatch.setitem(
        MODIFICATIONS, "make_nan", lambda waveform, sample_rate: waveform + np.float32("nan")
    )

    with pytest.raises(ValueError, match="not finite"):
        modify_file(path, tmp_path / "out.flac", "make_nan")
    assert not (tmp_path / "out.flac").exists()


def test_modify_file_float_above_one(tmp_path):
    """WAV float input with a sample > 1: flac16 would clip -> error and no file; wav-float
    keeps it."""
    samples = np.zeros(16000, dtype=np.float32)
    samples[100] = 1.5
    samples[200] = -0.25
    path = tmp_path / "in.wav"
    sf.write(path, samples, 16000, subtype="FLOAT")

    with pytest.raises(ValueError, match="largest absolute value 1.5"):
        modify_file(path, tmp_path / "out.flac", "identity", output_format="flac16")
    assert not (tmp_path / "out.flac").exists()

    modify_file(path, tmp_path / "out.wav", "identity", output_format="wav-float")
    decoded, _ = sf.read(tmp_path / "out.wav", dtype="float32")
    assert np.array_equal(decoded, samples)
