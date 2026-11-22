import hashlib

import numpy as np
import soundfile as sf

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.modify_file import modify_file

SAMPLE_RATE = 16000


def md5(array):
    return hashlib.md5(np.ascontiguousarray(array).tobytes()).hexdigest()


def random_int16(size=SAMPLE_RATE):
    """Random int16 samples including both extreme values."""
    samples = np.random.default_rng(0).integers(-32768, 32768, size, dtype=np.int16)
    samples[:4] = [-32768, 32767, 0, -1]
    return samples


def test_identity_flac16_original(tmp_path):
    """FLAC 16-bit -> --identity (original): identical int16 samples, FLAC PCM_16 output."""
    samples = random_int16()
    input_path = tmp_path / "in.flac"
    sf.write(input_path, samples, SAMPLE_RATE, subtype="PCM_16")

    result = modify_file(input_path, tmp_path / "out.flac", "identity")

    output_path = tmp_path / "out.flac"
    info = sf.info(output_path)
    assert (info.format, info.subtype, info.samplerate, info.channels) == (
        "FLAC",
        "PCM_16",
        SAMPLE_RATE,
        1,
    )
    # independent decoder (soundfile) against the generated array
    decoded, _ = sf.read(output_path, dtype="int16")
    assert md5(decoded) == md5(samples)
    # our ffmpeg decoder: int16 / 32768 exactly
    assert np.array_equal(decode_audio(output_path), samples.astype(np.float32) / 32768)
    assert result["output_format"] == "flac16"
    assert result["num_samples"] == samples.size


def test_identity_wav_float_original(tmp_path):
    """WAV 32-bit float -> --identity (original): identical float32 samples, WAV FLOAT
    output."""
    samples = np.random.default_rng(1).uniform(-1, 1, SAMPLE_RATE).astype(np.float32)
    samples[:8] = [1.0, -1.0, 0.0, 1e-8, -1e-20, 1e-30, 1e-38, -1e-45]
    input_path = tmp_path / "in.wav"
    sf.write(input_path, samples, SAMPLE_RATE, subtype="FLOAT")

    result = modify_file(input_path, tmp_path / "out.wav", "identity")

    output_path = tmp_path / "out.wav"
    info = sf.info(output_path)
    assert (info.format, info.subtype) == ("WAV", "FLOAT")
    decoded, _ = sf.read(output_path, dtype="float32")
    assert md5(decoded) == md5(samples)
    assert md5(decode_audio(output_path)) == md5(samples)
    assert result["output_format"] == "wav-float"


def test_identity_wav16_original(tmp_path):
    """WAV 16-bit PCM -> --identity (original): identical int16 samples, WAV PCM_16 output."""
    samples = random_int16()
    input_path = tmp_path / "in.wav"
    sf.write(input_path, samples, SAMPLE_RATE, subtype="PCM_16")

    modify_file(input_path, tmp_path / "out.wav", "identity")

    info = sf.info(tmp_path / "out.wav")
    assert (info.format, info.subtype) == ("WAV", "PCM_16")
    decoded, _ = sf.read(tmp_path / "out.wav", dtype="int16")
    assert md5(decoded) == md5(samples)


def test_identity_flac16_to_flac24(tmp_path):
    """FLAC 16-bit -> --output-format flac24: really 24-bit, the same values."""
    samples = random_int16()
    input_path = tmp_path / "in.flac"
    sf.write(input_path, samples, SAMPLE_RATE, subtype="PCM_16")

    modify_file(input_path, tmp_path / "out.flac", "identity", output_format="flac24")

    output_path = tmp_path / "out.flac"
    info = sf.info(output_path)
    assert (info.format, info.subtype) == ("FLAC", "PCM_24")
    # soundfile returns 24-bit samples shifted left by 8 bits in int32; the 16-bit values
    # are the top 16 bits and the 8 bits below them are zero
    decoded, _ = sf.read(output_path, dtype="int32")
    assert np.array_equal(decoded >> 16, samples)
    assert not np.any(decoded & 0xFFFF)
    assert np.array_equal(decode_audio(output_path), samples.astype(np.float32) / 32768)


def test_identity_flac24_original(tmp_path):
    """FLAC 24-bit -> --identity (original): FLAC PCM_24 output with identical values."""
    samples = np.random.default_rng(2).integers(-(2**23), 2**23, SAMPLE_RATE, dtype=np.int32)
    samples[:2] = [-(2**23), 2**23 - 1]
    input_path = tmp_path / "in.flac"
    sf.write(input_path, samples << 8, SAMPLE_RATE, subtype="PCM_24")

    modify_file(input_path, tmp_path / "out.flac", "identity")

    info = sf.info(tmp_path / "out.flac")
    assert (info.format, info.subtype) == ("FLAC", "PCM_24")
    decoded, _ = sf.read(tmp_path / "out.flac", dtype="int32")
    assert np.array_equal(decoded >> 8, samples)


def test_identity_flac16_to_wav_float(tmp_path):
    """FLAC 16-bit -> --output-format wav-float: WAV FLOAT with values int16 / 32768."""
    samples = random_int16()
    input_path = tmp_path / "in.flac"
    sf.write(input_path, samples, SAMPLE_RATE, subtype="PCM_16")

    modify_file(input_path, tmp_path / "out.wav", "identity", output_format="wav-float")

    info = sf.info(tmp_path / "out.wav")
    assert (info.format, info.subtype) == ("WAV", "FLOAT")
    decoded, _ = sf.read(tmp_path / "out.wav", dtype="float32")
    assert np.array_equal(decoded, samples.astype(np.float32) / 32768)


def test_identity_wav24_to_flac24(tmp_path):
    """WAV PCM_24 (not supported by original) -> --output-format flac24: identical values."""
    samples = np.random.default_rng(3).integers(-(2**23), 2**23, SAMPLE_RATE, dtype=np.int32)
    samples[:2] = [-(2**23), 2**23 - 1]
    input_path = tmp_path / "in.wav"
    sf.write(input_path, samples << 8, SAMPLE_RATE, subtype="PCM_24")

    modify_file(input_path, tmp_path / "out.flac", "identity", output_format="flac24")

    info = sf.info(tmp_path / "out.flac")
    assert (info.format, info.subtype) == ("FLAC", "PCM_24")
    decoded, _ = sf.read(tmp_path / "out.flac", dtype="int32")
    assert np.array_equal(decoded >> 8, samples)
