from pathlib import Path

from main_study_runner.config import CODEC_EXTENSIONS, RUNS, WAV_EXTENSION


def output_path(output_dir: str | Path, dataset: str, run: str, file_id: str) -> Path:
    """Path of the file audio-modifier writes for one run: <output_dir>/<dataset>/<run>/
    <file_id> with .mp3 / .m4a for a codec run and .wav otherwise.

    :param output_dir: Folder of all audio files of the main study.
    :param dataset: Name of the dataset.
    :param run: A key of RUNS.
    :param file_id: File id of the recording.
    :returns: The path.
    :raises ValueError: If the run is unknown.
    """
    if run not in RUNS:
        raise ValueError(f"unknown run {run!r}, choose from {list(RUNS)}")
    codec = RUNS[run]["params"].get("codec")
    extension = CODEC_EXTENSIONS[codec] if codec is not None else WAV_EXTENSION
    return Path(output_dir) / dataset / run / f"{file_id}{extension}"
