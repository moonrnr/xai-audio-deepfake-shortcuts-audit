import numpy as np
import pytest
import soundfile as sf

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.modify_file import modify_file


def write_corrupted_mp3(path):
    """MP3 with 2000 random bytes in the middle: ffmpeg skips the damaged frames, prints an
    error and still exits with 0."""
    rng = np.random.default_rng(0)
    noise = np.clip(0.3 * rng.standard_normal(32000), -1, 1).astype(np.float32)
    sf.write(path, noise, 16000, format="MP3")
    data = path.read_bytes()
    start = len(data) // 3
    garbage = rng.integers(0, 256, 2000, dtype=np.uint8).tobytes()
    path.write_bytes(data[:start] + garbage + data[start + 2000 :])
    return path


def test_decode_audio_keeps_rate_and_channels(tmp_path):
    """No resampling: 1 s at 44.1 kHz gives 44 100 samples."""
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros(44100, dtype=np.float32), 44100, subtype="FLOAT")

    waveform = decode_audio(path)

    assert waveform.dtype == np.float32
    assert waveform.size == 44100


def test_decode_audio_corrupted_mp3(tmp_path):
    """An error printed by ffmpeg is an error even when ffmpeg exits with 0."""
    path = write_corrupted_mp3(tmp_path / "in.mp3")

    with pytest.raises(RuntimeError, match="could not decode"):
        decode_audio(path)


def test_modify_file_corrupted_mp3(tmp_path):
    """The header of the corrupted MP3 is fine, decoding fails: no output file."""
    path = write_corrupted_mp3(tmp_path / "in.mp3")
    output_path = tmp_path / "out" / "out.flac"

    with pytest.raises(RuntimeError, match="could not decode"):
        modify_file(path, output_path, "identity", output_format="flac16")
    assert not output_path.exists()


@pytest.mark.parametrize(
    ("subtype", "output_format", "output_name"),
    [("PCM_16", "original", "out.flac"), ("PCM_24", "flac24", "out.flac")],
)
def test_modify_file_sample_count_mismatch(
    tmp_path, monkeypatch, subtype, output_format, output_name
):
    """Fewer decoded samples than the header of a lossless input says: error, no file. WAV
    PCM_24 is lossless too, although "original" does not support it."""
    path = tmp_path / ("in.flac" if subtype == "PCM_16" else "in.wav")
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000, subtype=subtype)
    monkeypatch.setattr(
        "audio_modifier.modify_file.decode_audio", lambda p: np.zeros(15999, dtype=np.float32)
    )

    with pytest.raises(RuntimeError, match="15999 samples"):
        modify_file(path, tmp_path / output_name, "identity", output_format=output_format)
    assert not (tmp_path / output_name).exists()
