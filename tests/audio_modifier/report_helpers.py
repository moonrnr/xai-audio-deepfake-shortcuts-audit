"""Helpers shared by the report tests (not a test module)."""

import csv

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def write_speech_like(path, subtype="PCM_16", seconds=1.0, peak=0.5):
    """Silence, a 440 Hz tone with noise, silence: every feature has a real value."""
    rng = np.random.default_rng(0)
    size = int(seconds * SAMPLE_RATE)
    time = np.arange(size // 2) / SAMPLE_RATE
    tone = peak * np.sin(2 * np.pi * 440 * time) + 0.01 * rng.standard_normal(time.size)
    waveform = np.zeros(size, dtype=np.float32)
    waveform[size // 4 : size // 4 + tone.size] = tone
    sf.write(path, waveform, SAMPLE_RATE, subtype=subtype)
    return path


def read_report(path):
    """Header and rows of a report, read with the csv module (all values are text)."""
    with open(path, encoding="utf-8", newline="") as file:
        lines = list(csv.reader(file))
    return lines[0], [dict(zip(lines[0], line, strict=True)) for line in lines[1:]]
