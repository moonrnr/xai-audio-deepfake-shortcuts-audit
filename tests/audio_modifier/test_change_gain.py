import math

import numpy as np
import pytest
import soundfile as sf
from gain_helpers import largest_gain_from, write_tones

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.config import FEATURE_NAMES, NO_CHANGE, PARAMETER_COLUMNS
from audio_modifier.modifications.gain.change_gain import change_gain
from audio_modifier.modify_file import modify_file
from audio_modifier.modify_file_with_report import modify_file_with_report

# features that a gain must not change (loudness is checked separately)
UNCHANGED = [name for name in FEATURE_NAMES if name != "average_loudness_dbfs"]

# one frequency step of the bandwidth measurement: sample rate / frame length (16000 / 400)
BANDWIDTH_BIN_HZ = 40.0


def test_change_gain_function():
    waveform = np.array([0.5, -0.25, 0.0], dtype=np.float32)

    result = change_gain(waveform, 16000, -6.0)

    assert result.dtype == np.float32
    expected = (waveform.astype(np.float64) * 10 ** (-6.0 / 20)).astype(np.float32)
    assert np.array_equal(result, expected)
    for gain_db in [math.nan, math.inf, -math.inf]:
        with pytest.raises(ValueError, match="finite"):
            change_gain(waveform, 16000, gain_db)


@pytest.mark.parametrize(
    ("subtype", "name", "dtype"), [("PCM_16", "in.flac", "int16"), ("FLOAT", "in.wav", "float32")]
)
def test_gain_0_same_as_identity(tmp_path, subtype, name, dtype):
    """--gain 0 multiplies by exactly 1.0: the same samples as --identity, bit-exact."""
    write_tones(tmp_path / name, subtype)
    suffix = name[2:]

    modify_file(tmp_path / name, tmp_path / f"identity{suffix}", "identity")
    modify_file(tmp_path / name, tmp_path / f"gain{suffix}", "gain", {"gain_db": 0.0})

    identity, _ = sf.read(tmp_path / f"identity{suffix}", dtype=dtype)
    gain, _ = sf.read(tmp_path / f"gain{suffix}", dtype=dtype)
    original, _ = sf.read(tmp_path / name, dtype=dtype)
    assert np.array_equal(gain, identity)
    assert np.array_equal(gain, original)


@pytest.mark.parametrize("gain_db", [-6.0, -12.0])
def test_negative_gain_wav_float(tmp_path, gain_db):
    """wav-float: samples = input x 10**(gain/20) in float64 -> float32, loudness + gain within
    1e-5 dB (float32 rounding of a sample is at most 2**-24 relative, i.e. < 1e-6 dB), all other
    features unchanged."""
    samples = write_tones(tmp_path / "in.wav", "FLOAT")
    output_path = tmp_path / "out.wav"

    row = modify_file_with_report(
        tmp_path / "in.wav", output_path, "gain", tmp_path / "r.csv", {"gain_db": gain_db}
    )

    assert row["status"] == "ok"
    expected = (samples.astype(np.float64) * 10 ** (gain_db / 20)).astype(np.float32)
    assert np.array_equal(sf.read(output_path, dtype="float32")[0], expected)
    assert np.array_equal(decode_audio(output_path), expected)
    change = float(row["average_loudness_dbfs_after"]) - float(row["average_loudness_dbfs_before"])
    assert abs(change - gain_db) < 1e-5
    for name in UNCHANGED:
        assert row[f"{name}_after"] == row[f"{name}_before"], name
    assert float(row["bandwidth_hz_before"]) < 8000


@pytest.mark.parametrize("gain_db", [-6.0, -12.0])
def test_negative_gain_flac16(tmp_path, gain_db):
    """flac16: loudness + gain within the 16-bit rounding tolerance, bandwidth within one
    frequency step, all other features unchanged.

    Loudness: rounding to 16 bit moves each sample by at most half a step (1/65536); so the RMS
    moves by at most 1/65536 too (triangle inequality), and the loudness by at most
    20 * log10(1 + (1/65536) / rms_after) dB.

    Bandwidth: the rounding error moves the level of the spectrum by a few hundredths of a dB
    at -50 dB. Here the spectrum falls very slowly at 6280 Hz (-49.997 dB before), so with
    -12 dB the last bin above -50 dB drops to -50.000 dB and the bandwidth goes down by one
    step (6280 -> 6240 Hz). Silence, the number of samples and the duration stay exact.
    """
    write_tones(tmp_path / "in.flac", "PCM_16")

    row = modify_file_with_report(
        tmp_path / "in.flac",
        tmp_path / "out.flac",
        "gain",
        tmp_path / "r.csv",
        {"gain_db": gain_db},
    )

    assert row["status"] == "ok"
    assert sf.info(tmp_path / "out.flac").subtype == "PCM_16"
    before = float(row["average_loudness_dbfs_before"])
    after = float(row["average_loudness_dbfs_after"])
    tolerance = 20 * math.log10(1 + (1 / 65536) / 10 ** (after / 20))
    assert abs(after - before - gain_db) <= tolerance
    bandwidth_change = float(row["bandwidth_hz_after"]) - float(row["bandwidth_hz_before"])
    assert abs(bandwidth_change) <= BANDWIDTH_BIN_HZ
    for name in UNCHANGED:
        if name != "bandwidth_hz":
            assert row[f"{name}_after"] == row[f"{name}_before"], name


@pytest.mark.parametrize("output_format", ["original", "flac24", "wav-float"])
def test_positive_gain_that_fits(tmp_path, output_format):
    """+6 dB on a signal with peak 0.25 gives a peak of about 0.5: no clipping."""
    write_tones(tmp_path / "in.flac", "PCM_16", peak=0.25)
    output_path = tmp_path / ("out.wav" if output_format == "wav-float" else "out.flac")

    result = modify_file(tmp_path / "in.flac", output_path, "gain", {"gain_db": 6}, output_format)

    assert result["params"] == {"gain_db": 6.0}
    assert 0.49 < np.max(np.abs(decode_audio(output_path))) < 0.51


@pytest.mark.parametrize(
    ("output_format", "name"), [("flac16", "out.flac"), ("flac24", "out.flac")]
)
def test_positive_gain_that_clips(tmp_path, output_format, name):
    """+12 dB on peak 0.5: error with the input peak, the peak after and the largest gain."""
    write_tones(tmp_path / "in.flac", "PCM_16", peak=0.5)

    with pytest.raises(ValueError) as error:
        modify_file(tmp_path / "in.flac", tmp_path / name, "gain", {"gain_db": 12.0}, output_format)

    message = str(error.value)
    assert message.startswith(f"gain +12.0 dB would clip ({output_format}): input peak 0.5, ")
    assert "after gain 1.99" in message
    # peak 0.5 -> 20 * log10(2) = 6.02 dB (a hair less for the 16 and 24-bit ranges)
    assert largest_gain_from(message) in (6.01, 6.02)
    assert message.endswith(" dB; or use --output-format wav-float")
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize(
    ("output_format", "name", "subtype"),
    [("flac16", "out.flac", "PCM_16"), ("flac24", "out.flac", "PCM_24")],
)
@pytest.mark.parametrize("peak", [0.3, 0.7071])
def test_gain_limit(tmp_path, output_format, name, subtype, peak):
    """The largest gain from the message works; 0.01 dB more fails."""
    write_tones(tmp_path / "in.wav", subtype, peak=peak)
    with pytest.raises(ValueError) as error:
        modify_file(tmp_path / "in.wav", tmp_path / name, "gain", {"gain_db": 20.0}, output_format)
    largest = largest_gain_from(str(error.value))

    with pytest.raises(ValueError, match="would clip"):
        modify_file(
            tmp_path / "in.wav", tmp_path / name, "gain", {"gain_db": largest + 0.01}, output_format
        )
    modify_file(tmp_path / "in.wav", tmp_path / name, "gain", {"gain_db": largest}, output_format)
    assert tmp_path.joinpath(name).exists()


def test_positive_gain_wav_float_no_limit(tmp_path):
    """wav-float has no range (since 0.9.0): +6 dB on peak 0.7 is written with a peak of about
    1.4 (0.7 x 10**(6/20) = 1.3967)."""
    written = write_tones(tmp_path / "in.wav", "FLOAT", peak=0.7)
    output_path = tmp_path / "out.wav"

    result = modify_file(tmp_path / "in.wav", output_path, "gain", {"gain_db": 6.0}, "wav-float")

    assert result["warnings"] == []
    after = sf.read(output_path, dtype="float32")[0]
    assert np.array_equal(after, change_gain(written, 16000, 6.0))
    assert 1.39 < np.max(np.abs(after)) < 1.40


def test_gain_not_finite_wav_float(tmp_path):
    """wav-float still refuses values that are not finite: +1000 dB overflows float32 to inf ->
    error, no file."""
    write_tones(tmp_path / "in.wav", "FLOAT")

    with pytest.raises(ValueError, match="not finite"):
        with np.errstate(over="ignore"):
            modify_file(
                tmp_path / "in.wav", tmp_path / "out.wav", "gain", {"gain_db": 1000.0}, "wav-float"
            )
    assert not (tmp_path / "out.wav").exists()


def test_gain_already_over_full_scale(tmp_path):
    """A WAV float input with a sample of 1.5: even gain 0 would clip with flac16; the largest
    gain is negative."""
    samples = np.zeros(16000, dtype=np.float32)
    samples[100] = 1.5
    sf.write(tmp_path / "in.wav", samples, 16000, subtype="FLOAT")

    with pytest.raises(ValueError, match=r"largest gain without clipping: -3\.5[0-9] dB"):
        modify_file(tmp_path / "in.wav", tmp_path / "out.flac", "gain", {"gain_db": 0.0}, "flac16")


def test_gain_digital_silence(tmp_path):
    """All zeros never clip, whatever the gain."""
    sf.write(tmp_path / "in.flac", np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

    modify_file(tmp_path / "in.flac", tmp_path / "out.flac", "gain", {"gain_db": 60.0})

    assert not np.any(decode_audio(tmp_path / "out.flac"))


def test_report_int_gain_db(tmp_path):
    """A Python caller passing the int -6: the run uses -6.0 and the report writes -6.0; all
    other parameter columns are NO_CHANGE."""
    write_tones(tmp_path / "in.flac", "PCM_16")

    row = modify_file_with_report(
        tmp_path / "in.flac", tmp_path / "out.flac", "gain", tmp_path / "r.csv", {"gain_db": -6}
    )

    assert row["status"] == "ok"
    assert row["gain_db"] == "-6.0"
    assert all(row[column] == NO_CHANGE for column in PARAMETER_COLUMNS if column != "gain_db")


@pytest.mark.parametrize("gain_db", [math.nan, math.inf, True, "-6"])
def test_report_bad_gain_db(tmp_path, gain_db):
    """Not a finite number: error before anything is processed, no row, no file."""
    write_tones(tmp_path / "in.flac", "PCM_16")

    with pytest.raises(ValueError, match="gain_db must be"):
        modify_file_with_report(
            tmp_path / "in.flac",
            tmp_path / "out.flac",
            "gain",
            tmp_path / "r.csv",
            {"gain_db": gain_db},
        )
    assert not (tmp_path / "out.flac").exists()
    assert not (tmp_path / "r.csv").exists()
