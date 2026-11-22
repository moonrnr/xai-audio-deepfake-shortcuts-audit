"""Helpers shared by the gain tests (not a test module)."""

import re

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def write_tones(path, subtype, peak=0.5, seconds=1.0):
    """0.25 s of zeros, tones at 440, 1000 and 3000 Hz (no noise: a real bandwidth below
    8 kHz; cosines: the tone starts at full level, so no frame is near the silence threshold),
    0.25 s of zeros. Returns the samples as written (float32)."""
    size = int(seconds * SAMPLE_RATE)
    time = np.arange(size // 2) / SAMPLE_RATE
    tones = sum(np.cos(2 * np.pi * frequency * time) for frequency in [440, 1000, 3000])
    waveform = np.zeros(size, dtype=np.float32)
    waveform[size // 4 : size // 4 + time.size] = peak * tones / np.max(np.abs(tones))
    sf.write(path, waveform, SAMPLE_RATE, subtype=subtype)
    return sf.read(path, dtype="float32")[0]


def largest_gain_from(message):
    """The largest gain without clipping, in dB, from a clipping error message."""
    return float(re.search(r"largest gain without clipping: ([+-][0-9.]+) dB", message).group(1))
