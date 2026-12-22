"""Settings of the explainer: STFT, grids, background noise and seed.

The next version adds a torch STFT; it must use exactly the same settings (torch.stft with
n_fft=N_FFT, hop_length=HOP_LENGTH, window=torch.hann_window(N_FFT) (periodic by default),
center=True, pad_mode="constant").
"""

from main_study_scorer.config import MODELS, SAMPLE_RATE_HZ
from xai_audio_deepfake_shortcuts_audit.features.config import THRESHOLD_DB

__all__ = ["MODELS", "SAMPLE_RATE_HZ"]

# STFT: 512 samples per frame (257 bins of 31.25 Hz at 16 kHz), step 160 samples (10 ms),
# periodic Hann window (librosa takes it from scipy with fftbins=True), frames centered on
# their sample, zeros added at both edges
N_FFT = 512
HOP_LENGTH = 160
WINDOW = "hann"
CENTER = True
PAD_MODE = "constant"

# grids: size of one cell in seconds and Hz; "main" is the grid of the study, "fine" the
# optional second grid (plan step 2.11)
GRIDS = {
    "main": {"cell_s": 0.1, "cell_hz": 500.0},
    "fine": {"cell_s": 0.05, "cell_hz": 250.0},
}

# models whose time step is longer: sonics_120s sees 120 s, so its cells are 10 times longer
# (main 1 s, fine 0.5 s); the other models have factor 1
TIME_FACTOR = {"sonics_120s": 10}

# level of the noise background in dB relative to the loudest 25 ms frame of the recording:
# 10 dB below the silence threshold of trim (now -40 dB)
NOISE_LEVEL_DB = THRESHOLD_DB - 10

# seed of the noise background (the same for every recording) and, with the file_id, of the
# random map
RANDOM_STATE = 4
