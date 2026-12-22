from pathlib import Path


def audio_file_path(audio_dir: str | Path, dataset: str, file_id: str) -> Path:
    """Path of the unmodified (identity) audio file of a recording, as the runner wrote it.

    :param audio_dir: Folder with the dataset folders, e.g. outputs/main_study/modified_files.
    :param dataset: Dataset of the recording, e.g. "01_asvspoof_2019".
    :param file_id: File id as text, e.g. "LA_E_8983191".
    :returns: <audio_dir>/<dataset>/identity/<file_id>.wav.
    """
    return Path(audio_dir) / dataset / "identity" / f"{file_id}.wav"
