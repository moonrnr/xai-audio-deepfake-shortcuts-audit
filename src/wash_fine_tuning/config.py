"""Settings of Stage 1 (docs/wash_fine_tuning_plan.md, sections 2, 3 and 5): the two models, the
recording lists, the folders, the columns of the result files and the timed maps."""

from pathlib import Path

# git commit of the authors' repository clovaai/aasist (plan, section 2); the program stops on
# another commit or on local changes
REPO_COMMIT = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"

# the scorer and explainer functions take a model name only to choose the code of the model;
# both models are the class Model of models/AASIST.py with the same input (nb_samp 64,600), the
# same output (embedding, logits [spoof, bona fide]), the same sinc filters (70 filters, first_conv
# 128) and the last encoder block encoder.5, so these functions always get "aasist"; the real
# name (aasist_l or aasist) is used only in the paths and in the rows of the result files
EXPLAINER_MODEL = "aasist"

# models of Stage 1: config and weights inside the repository, SHA-256 of the weights (plan,
# section 2), which recordings get a Grad-CAM map ("list_d" = 300, "random" = the 50 random
# recordings of notebook 15a) and the parts the model can run
MODELS = {
    "aasist_l": {
        "config": Path("config") / "AASIST-L.conf",
        "weights": Path("models") / "weights" / "AASIST-L.pth",
        "weights_sha256": "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
        "map_recordings": "list_d",
        "parts": ["scores", "maps", "times"],
    },
    # the large AASIST only checks the new code (its results exist from the main study)
    "aasist": {
        "config": Path("config") / "AASIST.conf",
        "weights": Path("models") / "weights" / "AASIST.pth",
        "weights_sha256": "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
        "map_recordings": "random",
        "parts": ["scores", "maps"],
    },
}

# parts of the program, always run in this order
PARTS = ["scores", "maps", "times"]

# default folders on the pod and default result folders (relative to the project folder)
DEFAULT_MODEL_REPO = Path("/workspace/repos/aasist")
DEFAULT_AUDIO_DIR = Path("/workspace/data/main_study/modified_files")
DEFAULT_OUTPUT_DIR = Path("results") / "wash_fine_tuning" / "stage_1"
DEFAULT_RAW_DIR = Path("outputs") / "wash_fine_tuning" / "stage_1_raw"

# list D (notebook 12a) and the list of notebook 15a (column "selection")
LIST_D_PATH = (
    Path("results")
    / "main_study"
    / "12a_main_study_select_recordings_output"
    / "main_study_recordings.csv"
)
RANDOM_LIST_PATH = (
    Path("results") / "main_study" / "15a_xai_recordings_output" / "15a_xai_recordings.csv"
)
DATASET = "01_asvspoof_2019"
LIST_D_PER_LABEL = 150
FILE_ID_PREFIX = "LA_E_"

# scores: with silence (identity) and without (trim_both), the two modes of the scorer
VERSIONS = ["identity", "trim_both"]
MODES = ["original", "full"]

# maps and times: recordings with silence, mode original, grid main (as run 03)
MAP_VERSION = "identity"
MAP_MODE = "original"
GRID = "main"
MAP_FOLDER = "grad_cam_main_original"

# times: the first recordings per label of the random recordings of 15a
TIMES_PER_LABEL = 5

# timed maps of one recording: (method, map, background, steps of IG)
TIMED_MAPS = [
    ("grad_cam", "grad_cam", None, None),
    ("ig", "ig_20", "zeros", 20),
    ("ig", "ig_20", "noise", 20),
    ("ig", "ig_50", "zeros", 50),
    ("ig", "ig_50", "noise", 50),
    ("ig", "ig_200", "zeros", 200),
    ("ig", "ig_200", "noise", 200),
    ("feature_ablation", "feature_ablation", "zeros", None),
    ("feature_ablation", "feature_ablation", "noise", None),
]

# two maps before the measurement that do not count: Grad-CAM runs the backward pass only down to
# encoder.5, IG also through the earlier layers and torch.istft
WARM_UP_MAPS = [
    ("grad_cam", "grad_cam", None, None),
    ("ig", "ig_20", "zeros", 20),
]

# statuses of a row
STATUS_OK = "ok"
STATUS_ERROR = "error"

# columns of the score file (one row per recording, version and mode) and of the times file
# (one row per timed map)
SCORE_COLUMNS = [
    "model",
    "mode",
    "version",
    "file_id",
    "label",
    "num_samples",
    "score_bonafide",
    "score_spoof",
    "score",
    "status",
    "error",
]
TIME_COLUMNS = [
    "model",
    "file_id",
    "label",
    "method",
    "map",
    "background",
    "ig_steps",
    "seconds",
    "status",
    "error",
    "device",
]
