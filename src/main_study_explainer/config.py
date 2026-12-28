"""Settings of the explainer: STFT, grids, background noise, seed, methods, files.

The STFT is computed with librosa (compute_stft); the methods turn it back into sound with
torch.istft (stft_forward) with the same settings: n_fft=N_FFT, hop_length=HOP_LENGTH,
window=torch.hann_window(N_FFT) (periodic by default), center=True (torch.istft has no pad_mode:
it removes N_FFT // 2 samples at both ends, which matches the zeros added by librosa).
"""

from pathlib import Path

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

# a coarse map (Grad-CAM) on the grid: a grid cell that its coarse cells cover by less than this
# share of its area stays empty (NaN), e.g. AASIST in 7,500-8,000 Hz (its layer ends at 7,692 Hz)
GRID_MIN_COVERAGE = 0.5

# level of the noise background in dB relative to the loudest 25 ms frame of the recording:
# 10 dB below the silence threshold of trim (now -40 dB)
NOISE_LEVEL_DB = THRESHOLD_DB - 10

# seed of the noise background (the same for every recording) and, with the file_id, of the
# random map
RANDOM_STATE = 4

# explanation methods (--method) and backgrounds of occlusion and IG (--background); Grad-CAM has
# no background
METHODS = ["occlusion", "ig", "grad_cam"]
BACKGROUNDS = ["zeros", "noise"]

# methods that --method all does not run (0.4.0): feature_ablation = occlusion with a mask of the
# grid cells, so the Nyquist bin and the last SONICS frame belong to the last band and column
EXTRA_METHODS = ["feature_ablation"]

# Integrated Gradients: number of steps (--ig-steps); 50 = captum's default, map name "ig"; any
# other number gets its own map name, e.g. "ig_200" (ig_map_name)
IG_DEFAULT_STEPS = 50

# --check-path: score of background + a * (recording - background) for these a (the path of IG;
# with zeros a quieter copy of the recording)
PATH_ALPHAS = [0, 0.001, 0.01, 0.1, 0.25, 0.5, 1.0]

# Grad-CAM: the maps of every model and the layer of each map (a name for model.get_submodule);
# checked against the authors' code in external/ (shapes for 64,600 samples / 5 s):
# - aasist: last block of the encoder, (64, 23, 29) = channels x frequency x time;
# - rawnet2: block5, (128, 29) = channels x time;
# - wav2vec: last block of the encoder, (64, 42, 67) = channels x 42 groups of learned features
#   (not frequencies) x time; the map is averaged over the 42 rows (time only);
# - sonics: no 2-D layer; the two convolutions of the tokenizer: temporal (dim x 42 tokens of
#   time; 1248 for 120 s) and spectral (dim x 128 mel bands)
GRAD_CAM_LAYERS = {
    "aasist": {"grad_cam": "encoder.5"},
    "rawnet2": {"grad_cam": "block5"},
    "wav2vec_la": {"grad_cam": "encoder.5"},
    "wav2vec_df": {"grad_cam": "encoder.5"},
    "sonics_5s": {
        "grad_cam_time": "encoder.st_tokenizer.temporal_tokenizer.conv1d",
        "grad_cam_frequency": "encoder.st_tokenizer.spectral_tokenizer.conv1d",
    },
    "sonics_120s": {
        "grad_cam_time": "encoder.st_tokenizer.temporal_tokenizer.conv1d",
        "grad_cam_frequency": "encoder.st_tokenizer.spectral_tokenizer.conv1d",
    },
}

# default files and folders, relative to the repo root: the pilot recordings of notebook 14a, the
# maps and logs (small CSV files) and the raw results (--save-raw, large, not in git)
DEFAULT_RECORDINGS_PATH = (
    Path("results") / "main_study" / "14a_xai_pilot_recordings_output" / "14a_pilot_recordings.csv"
)
DEFAULT_OUTPUT_DIR = Path("results") / "main_study" / "main_study_explainer_output"
DEFAULT_RAW_DIR = Path("outputs") / "main_study" / "main_study_explainer_raw"

# names of the log file, of the two tables of --check-stft and of the table of --check-path, in
# the folder of the model
LOG_NAME = "{model}_explainer_log.csv"
CHECK_SCORES_NAME = "{model}_check_stft_scores_{mode}.csv"
CHECK_CELLS_NAME = "{model}_check_stft_occlusion_cells_{mode}.csv"
CHECK_PATH_NAME = "{model}_check_path_{mode}.csv"

# file with the variant (--variant) of the maps in the folder of the model; written only for a
# variant other than identity, so the folders of the runs before 0.5.0 stay as they are
VARIANT_NAME = "variant.txt"

# --check-stft: largest allowed difference between two scores of the same input
CHECK_TOLERANCE = 0.001

# columns of the log, one row per map (map = grad_cam_time / grad_cam_frequency for SONICS,
# otherwise the method)
LOG_COLUMNS = [
    "started_utc",
    "explainer_version",
    "model",
    "dataset",
    "file_id",
    "label",
    "mode",
    "method",
    "map",
    "background",
    "grid",
    "status",
    "error",
    "seconds",
    "score_recording",
    "score_background",
    "map_sum",
    "convergence_delta",
    "raw_shape",
    "torch_version",
    "captum_version",
    "device",
]
