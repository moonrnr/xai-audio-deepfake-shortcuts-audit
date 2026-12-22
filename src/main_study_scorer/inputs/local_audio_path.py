from pathlib import Path

from main_study_runner.config import DEFAULT_OUTPUT_DIR


def local_audio_path(path: str, audio_dir: str | Path) -> Path:
    """Path of an audio file on the scoring computer: the folder of the full run in the report
    path (outputs/main_study/modified_files) replaced by audio_dir.

    The report paths are relative to the repo root of the computer that wrote the files; on the
    pod the files are in another folder.

    :param path: Path as in the report (posix), e.g.
        "outputs/main_study/modified_files/01_asvspoof_2019/identity/LA_E_1.wav".
    :param audio_dir: Folder that holds the dataset folders on this computer.
    :returns: audio_dir / "01_asvspoof_2019/identity/LA_E_1.wav".
    :raises ValueError: If the path does not start with the folder of the full run.
    """
    prefix = DEFAULT_OUTPUT_DIR.as_posix() + "/"
    if not path.startswith(prefix):
        raise ValueError(f"path does not start with {prefix}: {path}")
    return Path(audio_dir) / path[len(prefix) :]
