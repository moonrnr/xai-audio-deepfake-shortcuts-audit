"""Settings of the main-study scorer: the models (docs/experiment_plan.md, sections 2 and 7,
step 2), the modes, the folders and the columns of the score files."""

from pathlib import Path

from main_study_runner.config import DATASETS

# all recordings of the main study are 16 kHz mono (notebook 12a); the scorer never resamples
SAMPLE_RATE_HZ = 16000

# modes of the speech models (docs/models_summary.md, section 6, "Decision"): "original" = the
# authors' length handling (cut or repeat to the input length), "full" = the whole recording
MODES = ["original", "full"]

# speech datasets (scored by the speech models); SONICS is scored only by the SONICS models
SPEECH_DATASETS = [dataset for dataset in DATASETS if dataset != "05_sonics"]

# folder of the fairseq copy bundled in SSL_Anti-spoofing (installed in editable mode on the pod)
FAIRSEQ_DIR = "fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1/fairseq"

# shared settings of the two wav2vec models (unpacked into their entries in MODELS):
# - xlsr: XLS-R 300M, loaded by the authors' model.py l. 24 as 'xlsr2_300m.pt' from the current
#   folder, so <model-repo>/xlsr2_300m.pt (a symlink to /workspace/weights/xlsr/xlsr2_300m.pt,
#   setup_runpod.sh); the SHA-256 is computed on the file opened through that path;
# - weights_option: False = --weights is refused (the XLS-R path is fixed by the authors' code);
# - patched_files: the files of the bundled fairseq patched by setup_runpod.sh (torch >= 2.6,
#   NumPy >= 1.24); `git status --porcelain --untracked-files=no` must list exactly these, each
#   as modified, and no other file;
# - patch_checks: per patched file, texts that must be present (not in the unpatched file) and
#   texts that must not be present (in the unpatched file); checked on the unpatched clone in
#   external/ (tests/main_study_scorer/test_patches.py)
SSL_MODEL = {
    "xlsr": Path("xlsr2_300m.pt"),
    "xlsr_sha256": "b08927597f2c9eb2ebd7dcc3ac78ee4b5f6021cbac4b3a6c5a9deec445d80ed9",
    "weights_option": False,
    "patched_files": [
        f"{FAIRSEQ_DIR}/checkpoint_utils.py",
        f"{FAIRSEQ_DIR}/data/data_utils.py",
        f"{FAIRSEQ_DIR}/data/indexed_dataset.py",
        f"{FAIRSEQ_DIR}/modules/dynamic_crf_layer.py",
    ],
    "patch_checks": {
        # l. 313: weights_only=False, needed by torch >= 2.6 for the fairseq checkpoint
        f"{FAIRSEQ_DIR}/checkpoint_utils.py": {
            "present": ['torch.load(f, map_location=torch.device("cpu"), weights_only=False)'],
            "absent": ['torch.load(f, map_location=torch.device("cpu"))'],
        },
        # l. 484: np.int -> int; "int," alone is also in other lines, so with the line before it
        f"{FAIRSEQ_DIR}/data/data_utils.py": {
            "present": ["for s, e in parts),\n                    int,\n"],
            "absent": ["np.int,"],
        },
        # l. 123 and 330: np.float -> float; " float: 4," with the space (not ".float: 4,")
        f"{FAIRSEQ_DIR}/data/indexed_dataset.py": {
            "present": ["6: float,", " float: 4,"],
            "absent": ["6: np.float,", "np.float: 4,"],
        },
        # l. 108: np.float("inf") -> float("inf")
        f"{FAIRSEQ_DIR}/modules/dynamic_crf_layer.py": {
            "present": ['None], float("inf"))'],
            "absent": ['np.float("inf")'],
        },
    },
}

# models: folder of its score and log files (inside --scores-dir), datasets, modes, input
# length of mode "original", default folder of the authors' repository on the pod, folder of
# the model code inside the repository, default weights (relative = inside the repository,
# absolute = as it is; --weights replaces it) and the expected SHA-256 of the weights and git
# commit of the repository (plan, section 2); the scorer stops on another one, also with
# --weights
MODELS = {
    "aasist": {
        "folder": "01_aasist",
        "datasets": SPEECH_DATASETS,
        "modes": MODES,
        "input_samples": 64600,  # AASIST input length (~4 s at 16 kHz), data_utils.py l. 89
        "default_repo": Path("/workspace/repos/aasist"),
        "code_dir": Path("."),
        "weights": Path("models") / "weights" / "AASIST.pth",
        "weights_sha256": "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
        "repo_commit": "a04c9863f63d44471dde8a6abcb3b082b07cd1d1",
    },
    # ASVspoof 2021 DF baseline (B04); DF/Baseline-RawNet2/model.py, data_utils.py and
    # model_config_RawNet.yaml are symlinks to the same files in LA/Baseline-RawNet2/
    "rawnet2": {
        "folder": "02_rawnet2",
        "datasets": SPEECH_DATASETS,
        "modes": MODES,
        "input_samples": 64600,  # self.cut, LA/Baseline-RawNet2/data_utils.py l. 90
        "default_repo": Path("/workspace/repos/asvspoof2021"),
        "code_dir": Path("DF") / "Baseline-RawNet2",
        # outside the repository: unzipped from pre_trained_DF_RawNet2.zip (SHA-256 of the zip
        # db0f3e4ba6fdba23752e6e57e1507cd5b3de344d6a36c9699d4439be142dfbf5, not checked here)
        "weights": Path("/workspace/weights/rawnet2/unpacked/pre_trained_DF_RawNet2.pth"),
        "weights_sha256": "52d8ad5f524a0f600c7c876d7a157a8f06c44a03504d0b2795c852f5e42c9127",
        "repo_commit": "9b33f5eca887bd3bf629e3fb79428cd9bb7ac972",
    },
    # wav2vec 2.0 (XLS-R 300M) + AASIST of TakHemlata/SSL_Anti-spoofing, two fine-tuned weights
    # files (LA and DF) for the same model code; shared settings in SSL_MODEL above
    "wav2vec_la": {
        "folder": "03_wav2vec_la",
        "datasets": SPEECH_DATASETS,
        "modes": MODES,
        "input_samples": 64600,  # self.cut, data_utils_SSL.py l. 92
        "default_repo": Path("/workspace/repos/SSL_Anti-spoofing"),
        "code_dir": Path("."),
        "weights": Path("/workspace/weights/ssl_anti_spoofing/LA_model.pth"),
        "weights_sha256": "bd6f36097259fe54e7004eb983651e5304d807be81156dbd04faccb70d91e10c",
        "repo_commit": "4acaa61dcef5f7610f43aa4d0b29c4559b970cd2",
        **SSL_MODEL,
    },
    "wav2vec_df": {
        "folder": "04_wav2vec_df",
        "datasets": SPEECH_DATASETS,
        "modes": MODES,
        "input_samples": 64600,  # self.cut, data_utils_SSL.py l. 92
        "default_repo": Path("/workspace/repos/SSL_Anti-spoofing"),
        "code_dir": Path("."),
        "weights": Path("/workspace/weights/ssl_anti_spoofing/Best_LA_model_for_DF.pth"),
        "weights_sha256": "1cf904f1d84c867c278cd42161df5367939d61cc28bfefd239bc995af59c2804",
        "repo_commit": "4acaa61dcef5f7610f43aa4d0b29c4559b970cd2",
        **SSL_MODEL,
    },
}

# end of model_repo_commit of a patched repository: "<commit>+patch"
PATCH_SUFFIX = "+patch"

# value of model_repo_commit when the repository folder has no git (only a warning)
UNKNOWN_COMMIT = "unknown"

# default folders and files, relative to the repo root: the list of recordings of notebook 12a
# (labels) and the score and log files (committed); the audio folder and the runner reports are the
# defaults of main_study_runner (DEFAULT_OUTPUT_DIR, DEFAULT_REPORTS_DIR)
DEFAULT_RECORDINGS_PATH = (
    Path("results")
    / "main_study"
    / "12a_main_study_select_recordings_output"
    / "main_study_recordings.csv"
)
DEFAULT_SCORES_DIR = Path("results") / "main_study" / "main_study_scorer_output"

# names of the score file and of the log file of one model and dataset (same folder)
SCORES_NAME = "{model}_{dataset}.csv"
LOG_NAME = "{model}_{dataset}_scorer_log.csv"

# status of a row: ok, or an error of this file and mode (written down, the scorer goes on)
SCORE_STATUSES = ["ok", "error"]

# columns of the score files, one row per file and mode; the model and the dataset are in the
# file name, the values that are the same for a whole run are in the log file
SCORE_COLUMNS = [
    "mode",
    "run",
    "file_id",
    "label",
    "status",
    "error",
    "num_samples",
    "score_bonafide",
    "score_spoof",
]

# columns of the log files, one row per dataset every time the scorer is run (also when the run
# is interrupted: then the counts are the ones until the interruption)
LOG_COLUMNS = [
    "started_utc",
    "finished_utc",
    "scorer_version",
    "model",
    "dataset",
    "modes",
    "torch_version",
    "cuda_version",
    "cudnn_version",
    "device",
    "weights_sha256",
    "model_repo_commit",
    "determinism_check",
    "n_scored",
    "n_skipped",
    "n_errors",
]

# a progress line is printed after every PROGRESS_EVERY files of a dataset
PROGRESS_EVERY = 100
