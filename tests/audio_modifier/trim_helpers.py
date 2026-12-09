"""Helpers shared by the trim tests (not a test module)."""

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
# the signal: 0.4 s silence, 1 s tones, 0.3 s + 37 samples silence (the length is not a
# multiple of the hop on purpose)
LEAD = int(0.4 * SAMPLE_RATE)
BODY = SAMPLE_RATE
TRAIL = int(0.3 * SAMPLE_RATE) + 37
HOP_S = 0.01


def make_trim_signal(smooth=True, noise_dbfs=None):
    """Silence, tones at 440, 1000 and 3000 Hz (peak 0.5), silence, quantized to 16 bit.

    :param smooth: Start and end the tones with a 20 ms raised-cosine ramp (True) or abruptly.
    :param noise_dbfs: Level of white noise in the silence (RMS in dBFS); None for true zeros.
    :returns: int16 array of samples.
    """
    rng = np.random.default_rng(1)
    time = np.arange(BODY) / SAMPLE_RATE
    tones = sum(np.cos(2 * np.pi * frequency * time) for frequency in [440, 1000, 3000])
    tones = 0.5 * tones / np.max(np.abs(tones))
    if smooth:
        size = int(0.02 * SAMPLE_RATE)
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(size) / size)
        tones[:size] *= ramp
        tones[-size:] *= ramp[::-1]
    waveform = np.concatenate([np.zeros(LEAD), tones, np.zeros(TRAIL)])
    if noise_dbfs is not None:
        noise = 10 ** (noise_dbfs / 20) * rng.standard_normal(waveform.size)
        silent = np.ones(waveform.size, dtype=bool)
        silent[LEAD : LEAD + BODY] = False
        waveform[silent] = noise[silent]
    return np.round(waveform * 32767).astype(np.int16)


def write_trim_signal(path, subtype="PCM_16", **kwargs):
    """Write make_trim_signal to path (FLAC/WAV 16-bit, or WAV float with the same values);
    returns the samples as float32 (value / 32768, as decoded)."""
    samples = make_trim_signal(**kwargs)
    if subtype == "FLOAT":
        sf.write(path, samples.astype(np.float32) / 32768, SAMPLE_RATE, subtype="FLOAT")
    else:
        sf.write(path, samples, SAMPLE_RATE, subtype=subtype)
    return samples.astype(np.float32) / 32768
