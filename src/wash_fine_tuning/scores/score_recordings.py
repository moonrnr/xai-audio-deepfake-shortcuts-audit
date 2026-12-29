from pathlib import Path

import pandas as pd

from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio
from main_study_scorer.models.aasist.predict_aasist import predict_aasist
from wash_fine_tuning.config import (
    EXPLAINER_MODEL,
    MODES,
    STATUS_ERROR,
    STATUS_OK,
    VERSIONS,
)


def score_recordings(
    model, model_name: str, recordings: pd.DataFrame, audio_dir: str | Path, device: str
) -> list[dict]:
    """Score every recording in both versions (with and without silence) and both modes.

    Every recording is read from the folder of its own dataset, once for its two modes. An error
    of one file and mode is printed and written as an error row with its full message, and the
    scoring goes on.

    :param model: The loaded model (load_aasist_model).
    :param model_name: config.MODEL_NAME (written into the rows).
    :param recordings: The recordings (dataset, file_id, label).
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param device: "cuda" or "cpu".
    :returns: One row per version, recording and mode (config.SCORE_COLUMNS); score =
        score_bonafide - score_spoof, nothing rounded.
    """
    rows = []
    for version in VERSIONS:
        for recording in recordings.itertuples(index=False):
            waveform, read_error = None, None
            try:
                waveform = read_audio(
                    audio_file_path(audio_dir, recording.dataset, recording.file_id, version)
                )
            except Exception as error:  # written down, the scoring goes on
                read_error = error
            for mode in MODES:
                row = {
                    "model": model_name,
                    "dataset": recording.dataset,
                    "mode": mode,
                    "version": version,
                    "file_id": recording.file_id,
                    "label": recording.label,
                    "num_samples": None,
                    "score_bonafide": None,
                    "score_spoof": None,
                    "score": None,
                    "status": STATUS_OK,
                    "error": None,
                }
                try:
                    if read_error is not None:
                        raise read_error
                    model_input = prepare_input(waveform, mode, EXPLAINER_MODEL)
                    score_bonafide, score_spoof = predict_aasist(model, model_input, device)
                    row["num_samples"] = waveform.size
                    row["score_bonafide"] = score_bonafide
                    row["score_spoof"] = score_spoof
                    row["score"] = score_bonafide - score_spoof
                except Exception as error:  # written down, the scoring goes on
                    row["status"] = STATUS_ERROR
                    row["error"] = f"{type(error).__name__}: {error}".replace("\n", " ")
                    where = f"{version} {mode} {recording.dataset} {recording.file_id}"
                    print(f"  error: {where}: {row['error']}", flush=True)
                rows.append(row)
    return rows
