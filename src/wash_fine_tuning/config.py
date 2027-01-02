"""Settings of the program: the model AASIST-L, the maps, the folders on the pod and the columns of
the result files. The program knows no stages and no lists: the command gives the list of
recordings, the parts, the maps and the folders."""

from pathlib import Path

# git commit of the authors' repository clovaai/aasist (docs/wash_fine_tuning_plan.md, section 2);
# the program stops on another commit or on local changes
REPO_COMMIT = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"

# the scorer and explainer functions take a model name only to choose the code of the model;
# AASIST-L is the class Model of models/AASIST.py with the same input (nb_samp 64,600), the same
# output (embedding, logits [spoof, bona fide]), the same sinc filters (70 filters, first_conv
# 128) and the last encoder block encoder.5 as the large AASIST, so these functions always get
# "aasist"; the name MODEL_NAME is used only in the paths and in the rows of the result files
EXPLAINER_MODEL = "aasist"

# the model: its name, config and weights inside the repository, SHA-256 of the weights (plan,
# section 2)
MODEL_NAME = "aasist_l"
MODEL = {
    "config": Path("config") / "AASIST-L.conf",
    "weights": Path("models") / "weights" / "AASIST-L.pth",
    "weights_sha256": "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
}

# parts of the program (--parts), always run in this order
PARTS = ["scores", "maps"]

# default folders on the pod
DEFAULT_MODEL_REPO = Path("/workspace/repos/aasist")
DEFAULT_AUDIO_DIR = Path("/workspace/data/main_study/modified_files")

# columns of the list of recordings (--recordings) that the program reads
RECORDING_COLUMNS = ["dataset", "file_id", "label"]
LABELS = ["bonafide", "spoof"]

# scores: with silence (identity) and without (trim_both), the two modes of the scorer
VERSIONS = ["identity", "trim_both"]
MODES = ["original", "full"]

# maps: recordings with silence, mode original, grid main, as run 03
MAP_VERSION = "identity"
MAP_MODE = "original"
GRID = "main"

# maps (--maps) and their jobs (method, map name, background): IG with 200 steps, IG and feature
# ablation with zeros and noise; folder of a map = <map>_<background>_main_original, as run 03
METHODS = ["grad_cam", "ig", "feature_ablation"]
IG_STEPS = 200
MAP_JOBS = {
    "grad_cam": [("grad_cam", "grad_cam", None)],
    "ig": [("ig", "ig_200", "zeros"), ("ig", "ig_200", "noise")],
    "feature_ablation": [
        ("feature_ablation", "feature_ablation", "zeros"),
        ("feature_ablation", "feature_ablation", "noise"),
    ],
}
# backgrounds of IG and feature ablation (--backgrounds; default both, as in Stages 1-3)
BACKGROUNDS = ["zeros", "noise"]
# --weights: the file in the folder of the model that names the weights of its results; without
# --weights it is not written (results without it belong to the weights of the authors)
WEIGHTS_FILE = "weights.json"
AUTHORS_WEIGHTS = "authors"
# only Grad-CAM gets a raw file (the raw files of IG and feature ablation are large)
RAW_METHODS = ["grad_cam"]

# statuses of a row
STATUS_OK = "ok"
STATUS_ERROR = "error"

# columns of the score file (one row per recording, version and mode)
SCORE_COLUMNS = [
    "model",
    "dataset",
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

# ---- training of Stage 4 (python -m wash_fine_tuning.training; plan, section 8.1) ----
# classes of the cross-entropy: the order of the outputs of the model (logits [spoof, bona fide])
LABEL_INDEX = {"spoof": 0, "bonafide": 1}
# only recordings of this subset are trained on (the column subset of the list)
TRAIN_SUBSET = "train"
# proposed values of section 8.1: batch size, constant learning rate, Adam as the authors
# (config/AASIST-L.conf l. 23-28)
BATCH_SIZE = 16
LEARNING_RATE = 1e-5
ADAM_BETAS = (0.9, 0.999)
WEIGHT_DECAY = 1e-4
# BatchNorm: "stored" = the mean values of the authors are kept (BatchNorm in evaluation mode, its
# weights still learn); "updated" = they are computed again (the whole model in training mode)
BATCHNORM_SETTINGS = ["stored", "updated"]
# the model input of mode original (64,600 samples)
INPUT_SAMPLES = 64600
# default folders: the recordings of Stage 4 on the pod (notebook 19e), the saved models (not in
# git) and the settings and step rows of every run
DEFAULT_TRAINING_AUDIO_DIR = Path("/workspace/data/wash_fine_tuning/modified_files")
DEFAULT_MODELS_DIR = Path("outputs") / "wash_fine_tuning" / "stage_4"
DEFAULT_TRAINING_RESULTS_DIR = Path("results") / "wash_fine_tuning" / "stage_4"
# files of a run
SETTINGS_FILE = "settings.json"
STEPS_FILE = "steps.csv"
EPOCH_FILE = "epoch_{epoch}.pt"
# columns of steps.csv, one row per training step
STEP_COLUMNS = [
    "epoch",
    "step",
    "recordings",
    "first_file_id",
    "cross_entropy",
    "silence_share",
    "empty_maps",
    "seconds",
]
# one line of progress after every ... steps
PROGRESS_STEPS = 50

# ---- measurement on dev_2000 before the training and after every epoch (plan, sections 8.2
# and 8.3; option --measure of the training) ----
# only recordings of this subset are measured
MEASURE_SUBSET = "dev"
# recordings per forward pass of the measurement (with the gradient of the Grad-CAM map)
MEASURE_BATCH = 16
# files of a run: the measurements (shown), the dependence (hidden until the choice of the penalty
# strength and the BatchNorm setting, section 8.3), and the values of every recording
MEASUREMENTS_FILE = "measurements.csv"
DEPENDENCE_FILE = "dependence.csv"
WITH_SILENCE_FILE = "recordings_with_silence.csv"
WITHOUT_SILENCE_FILE = "recordings_without_silence.csv"
MEASUREMENT_COLUMNS = [
    "epoch",
    "recordings",
    "eer_pct",
    "score_distance",
    "share_bonafide_pct",
    "share_spoof_pct",
    "equal_share_bonafide_pct",
    "equal_share_spoof_pct",
    "empty_maps",
    "seconds",
]
DEPENDENCE_COLUMNS = [
    "epoch",
    "recordings",
    "eer_without_pct",
    "changed_bonafide",
    "changed_bonafide_pct",
    "changed_spoof",
    "changed_spoof_pct",
]
WITH_SILENCE_COLUMNS = ["epoch", "file_id", "label", "score", "silence_share", "empty"]
WITHOUT_SILENCE_COLUMNS = ["epoch", "file_id", "label", "score"]
# the only line about the dependence on the screen and in the help of --measure
DEPENDENCE_NOTE = (
    "open it only after the penalty strength and the BatchNorm setting are chosen "
    "(plan, section 8.3)"
)
