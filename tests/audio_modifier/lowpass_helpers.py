"""Helpers shared by the low-pass tests (not a test module)."""

import numpy as np

SAMPLE_RATE = 16000
NYQUIST = SAMPLE_RATE / 2
STEP_HZ = 40.0  # one frequency step of measure_bandwidth (16000 / 400)

# the four designs of the comparison (notebook 11a); "fir" is the provisional default
DESIGNS = {
    "butterworth": {"type": "butterworth", "order": 8, "stop_atten_db": 60.0},
    "chebyshev2": {"type": "chebyshev2", "order": 8, "stop_atten_db": 60.0},
    "elliptic": {"type": "elliptic", "order": 6, "pass_ripple_db": 0.1, "stop_atten_db": 60.0},
    "fir": {"type": "fir_kaiser", "stop_atten_db": 80.0, "transition_hz": 200.0},
}


def white_noise(seconds=3.0, seed=0):
    """White noise with RMS 0.1 (float32)."""
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)
