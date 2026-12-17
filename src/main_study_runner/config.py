"""Settings of the main-study runner: the runs of the main study (docs/experiment_plan.md,
section 3), the datasets, the folders and the columns of the runner log."""

from pathlib import Path

# version of audio-modifier the main study is written with; the runner stops on another one
EXPECTED_AUDIO_MODIFIER_VERSION = "1.0.0"

# datasets of the list of recordings (notebook 12a), in the order they are run
DATASETS = [
    "01_asvspoof_2019",
    "02_asvspoof_2021_la",
    "03_asvspoof_2021_df",
    "04_in_the_wild",
    "05_sonics",
]

# number of recordings of the list of 12a per dataset (150 bona fide + 150 spoof, or 300 fake)
RECORDINGS_PER_DATASET = 300

# columns the list of recordings must have
RECORDING_COLUMNS = ["dataset", "file_id", "label", "path", "resample_via_hz"]

# the only values of resample_via_hz in the list (plan, section 3, resample rule)
RESAMPLE_VIA_VALUES_HZ = [4000, 8000]

# runs of the main study (plan, section 3), in the order they are run: run name ->
# modification of audio-modifier, its parameters and the output format. "resample" takes its
# value from the column resample_via_hz of the list of recordings (run_params). The codec runs
# keep the output format "original" (audio-modifier writes the .mp3 / .m4a file) and are then
# decoded to WAV float (decode_codec_file)
RUNS = {
    "identity": {"modification": "identity", "params": {}, "output_format": "wav-float"},
    "gain_-6": {"modification": "gain", "params": {"gain_db": -6.0}, "output_format": "wav-float"},
    "trim_both": {
        "modification": "trim",
        "params": {"trim_position": "both"},
        "output_format": "wav-float",
    },
    "lowpass_3000": {
        "modification": "lowpass",
        "params": {"lowpass_hz": 3000.0},
        "output_format": "wav-float",
    },
    "resample": {"modification": "resample", "params": {}, "output_format": "wav-float"},
    "mp3_32": {
        "modification": "codec",
        "params": {"codec": "mp3", "bitrate_kbps": 32.0},
        "output_format": "original",
    },
    "mp3_80": {
        "modification": "codec",
        "params": {"codec": "mp3", "bitrate_kbps": 80.0},
        "output_format": "original",
    },
    "mp3_160": {
        "modification": "codec",
        "params": {"codec": "mp3", "bitrate_kbps": 160.0},
        "output_format": "original",
    },
    "aac_24": {
        "modification": "codec",
        "params": {"codec": "aac", "bitrate_kbps": 24.0},
        "output_format": "original",
    },
    "aac_48": {
        "modification": "codec",
        "params": {"codec": "aac", "bitrate_kbps": 48.0},
        "output_format": "original",
    },
    "aac_96": {
        "modification": "codec",
        "params": {"codec": "aac", "bitrate_kbps": 96.0},
        "output_format": "original",
    },
}

# runs left out per dataset: SONICS songs are already MP3 (plan, section 4)
SKIPPED_RUNS = {"05_sonics": ["mp3_32", "mp3_80", "mp3_160"]}

# file extension of the output of audio-modifier: per codec, otherwise WAV float
CODEC_EXTENSIONS = {"mp3": ".mp3", "aac": ".m4a"}
WAV_EXTENSION = ".wav"

# default folders, relative to the repo root: the audio files (outputs/ is not in git) and the
# reports (committed); a trial run (--limit) must use other folders
DEFAULT_OUTPUT_DIR = Path("outputs") / "main_study" / "modified_files"
DEFAULT_REPORTS_DIR = Path("results") / "main_study" / "main_study_runner_output"

# names of the files of one dataset in the reports folder
REPORT_NAME = "{dataset}_report.csv"
LOG_NAME = "{dataset}_runner_log.csv"

# steps of the runner log: the run of audio-modifier and the decoding of a codec file
STEPS = ["modify", "decode"]

# status of a step in the runner log: ok, an expected error (written to the report of
# audio-modifier too, for "modify") or another exception (crash, no report row)
LOG_STATUSES = ["ok", "error", "crash"]

# columns of the runner log, one row per step that was done (a skipped step has no row)
LOG_COLUMNS = [
    "timestamp_utc",
    "runner_version",
    "audio_modifier_version",
    "ffmpeg_version",
    "dataset",
    "run",
    "file_id",
    "step",
    "input_path",
    "output_path",
    "status",
    "error",
    "seconds",
    "num_samples",
]
