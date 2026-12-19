import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from main_study_scorer.audio.fit_length import fit_length
from main_study_scorer.audio.read_audio import read_audio
from main_study_scorer.config import MODELS, PROGRESS_EVERY, SAMPLE_RATE_HZ
from main_study_scorer.inputs.local_audio_path import local_audio_path
from main_study_scorer.output.append_score_row import append_score_row
from main_study_scorer.output.build_score_row import build_score_row
from main_study_scorer.resume.read_done_keys import read_done_keys


def score_dataset(
    inputs: pd.DataFrame,
    model_name: str,
    modes: list[str],
    model,
    predict: Callable,
    audio_dir: str | Path,
    csv_path: str | Path,
    fixed: dict,
    device: str,
) -> dict[str, Counter]:
    """Score every file of one dataset in every chosen mode and append one row per file and mode
    to the score file at once.

    A (model, mode, path) that already has an "ok" row is skipped, so the same command continues
    an interrupted run. Every file is read once for all its modes. An error of one file and mode
    (e.g. a file that cannot be read, or a recording too short for mode "full") is printed and
    written as an error row, and the scoring goes on.

    :param inputs: Files of the dataset (build_input_list).
    :param model_name: Key of config.MODELS.
    :param modes: Modes to score, e.g. ["original", "full"].
    :param model: The loaded model.
    :param predict: Its prediction function (load_model).
    :param audio_dir: Folder of the audio files on this computer (local_audio_path).
    :param csv_path: Score file of the model and dataset (score_csv_path).
    :param fixed: Values of the same columns in every row: scorer_version, torch_version,
        cuda_version, cudnn_version, device, weights_sha256, model_repo_commit.
    :param device: "cuda" or "cpu".
    :returns: Mode -> Counter of "scored", "skipped" and "error".
    """
    done = read_done_keys(csv_path)
    counts = {mode: Counter() for mode in modes}
    input_samples = MODELS[model_name]["input_samples"]
    start = time.perf_counter()

    for number, item in enumerate(inputs.itertuples(index=False), start=1):
        todo = [mode for mode in modes if (model_name, mode, item.path) not in done]
        for mode in modes:
            if mode not in todo:
                counts[mode]["skipped"] += 1
        if todo:
            waveform, read_error = None, None
            try:
                waveform = read_audio(local_audio_path(item.path, audio_dir))
            except Exception as error:  # written down, the scoring goes on
                read_error = error
            for mode in todo:
                values = {
                    **fixed,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    "model": model_name,
                    "mode": mode,
                    "dataset": item.dataset,
                    "run": item.run,
                    "file_id": item.file_id,
                    "label": item.label,
                    "path": item.path,
                    "status": "ok",
                    "error": None,
                    "num_samples": None,
                    "duration_s": None,
                    "input_samples": None,
                    "score_bonafide": None,
                    "score_spoof": None,
                    "seconds": None,
                }
                try:
                    if read_error is not None:
                        raise read_error
                    model_input = fit_length(waveform, mode, input_samples)
                    predict_start = time.perf_counter()
                    score_bonafide, score_spoof = predict(model, model_input, device)
                    values.update(
                        {
                            "num_samples": waveform.size,
                            "duration_s": waveform.size / SAMPLE_RATE_HZ,
                            "input_samples": model_input.size,
                            "score_bonafide": score_bonafide,
                            "score_spoof": score_spoof,
                            "seconds": round(time.perf_counter() - predict_start, 4),
                        }
                    )
                    counts[mode]["scored"] += 1
                except Exception as error:  # written down, the scoring goes on
                    message = f"{type(error).__name__}: {error}".replace("\n", " ")
                    values.update({"status": "error", "error": message})
                    counts[mode]["error"] += 1
                    print(f"  error: {item.path} ({mode}): {message}", flush=True)
                append_score_row(csv_path, build_score_row(values))

        if number % PROGRESS_EVERY == 0 or number == len(inputs):
            totals = sum(counts.values(), Counter())
            rate = number / max(time.perf_counter() - start, 1e-9)
            print(
                f"[{item.dataset}] {number}/{len(inputs)} files: scored {totals['scored']}, "
                f"skipped {totals['skipped']}, errors {totals['error']} ({rate:.1f} files/s)",
                flush=True,
            )
    return counts
