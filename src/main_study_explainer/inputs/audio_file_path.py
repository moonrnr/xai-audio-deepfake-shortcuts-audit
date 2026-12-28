from pathlib import Path

from main_study_runner.config import RUNS
from main_study_runner.paths.decoded_path import decoded_path
from main_study_runner.paths.output_path import output_path


def audio_file_path(
    audio_dir: str | Path, dataset: str, file_id: str, variant: str = "identity"
) -> Path:
    """Path of the WAV file of a recording in one run of the modification study, as the runner
    wrote it (output_path; a codec run is read from its decoded WAV file, decoded_path).

    :param audio_dir: Folder with the dataset folders, e.g. outputs/main_study/modified_files.
    :param dataset: Dataset of the recording, e.g. "01_asvspoof_2019".
    :param file_id: File id as text, e.g. "LA_E_8983191".
    :param variant: Run of the modification study (a key of main_study_runner.config.RUNS);
        "identity" = the unmodified recording.
    :returns: <audio_dir>/<dataset>/<variant>/<file_id>.wav, e.g. .../identity/LA_E_1.wav.
    :raises ValueError: If the variant is not a run of the modification study.
    """
    path = output_path(audio_dir, dataset, variant, file_id)
    return decoded_path(path) if RUNS[variant]["params"].get("codec") else path
