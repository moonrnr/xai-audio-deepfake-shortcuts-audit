"""Helpers shared by the codec tests (not a test module)."""

import numpy as np
import scipy.signal
import soundfile as sf

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.modify_file import modify_file

SAMPLE_RATE = 16000
CODEC_RUNS = [("mp3", 32), ("mp3", 80), ("mp3", 160), ("aac", 24), ("aac", 48), ("aac", 96)]
EXTENSIONS = {"mp3": ".mp3", "aac": ".m4a"}


def burst_in_silence(length=48000, seed=3):
    """Silence with a noise burst (RMS 0.1, Hann-shaped) in the middle (float32)."""
    waveform = np.zeros(length, dtype=np.float32)
    burst = np.random.default_rng(seed).standard_normal(length // 3) * np.hanning(length // 3)
    start = length // 3
    waveform[start : start + burst.size] = (0.1 * burst).astype(np.float32)
    return waveform


def run_codec(folder, waveform, codec, bitrate, name="out"):
    """Write waveform as a WAV float input, run --codec with modify_file and decode the output.

    :returns: (decoded output samples, path of the written .mp3 / .m4a file)
    """
    input_path = folder / f"{name}_in.wav"
    sf.write(input_path, waveform, SAMPLE_RATE, subtype="FLOAT")
    output_path = folder / f"{name}{EXTENSIONS[codec]}"
    params = {"codec": codec, "bitrate_kbps": bitrate}
    modify_file(input_path, output_path, "codec", params, overwrite=True)
    return decode_audio(output_path), output_path


def mp3_length(length):
    """Length of the decoded MP3 for an input of length samples (measured, ffmpeg 9.0): 47 - r
    extra samples at the end when r = length mod 576 is 1 to 46, otherwise the same."""
    remainder = length % 576
    return length + (47 - remainder if 1 <= remainder <= 46 else 0)


def lag_samples(before, after, max_lag=2000):
    """Lag (in samples) at which after best matches before; 0 = no time shift."""
    correlation = scipy.signal.correlate(after, before, mode="full", method="fft")
    lags = scipy.signal.correlation_lags(after.size, before.size, mode="full")
    window = np.abs(lags) <= max_lag
    return int(lags[window][np.argmax(correlation[window])])
