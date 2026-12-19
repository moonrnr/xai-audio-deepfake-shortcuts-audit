import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from main_study_scorer.audio.fit_length import fit_length
from main_study_scorer.audio.read_audio import read_audio
from main_study_scorer.config import MODELS, PROGRESS_EVERY
from main_study_scorer.inputs.local_audio_path import local_audio_path
from main_study_scorer.log.append_log_row import append_log_row
from main_study_scorer.log.build_log_row import build_log_row
from main_study_scorer.output.append_score_row import append_score_row
from main_study_scorer.output.build_score_row import build_score_row
from main_study_scorer.resume.read_done_keys import read_done_keys


def score_dataset(
    inputs: pd.DataFrame,
    model_name: str,
    dataset: str,
    modes: list[str],
    model,
    predict: Callable,
    audio_dir: str | Path,
    csv_path: str | Path,
    log_path: str | Path,
    run_info: dict,
    device: str,
) -> dict[str, Counter]:
    """Score every file of one dataset in every chosen mode, append one row per file and mode
    to the score file at once and, at the end, one row to the log file.

    A (mode, run, file_id) that already has an "ok" row is skipped, so the same command
    continues an interrupted run. Every file is read once for all its modes. An error of one
    file and mode (e.g. a file that cannot be read, or a recording too short for mode "full") is
    printed and written as an error row, and the scoring goes on. The log row is written also
    when the scoring stops early (an exception or Ctrl+C), with the time of the stop and the
    counts until then.

    :param inputs: Files of the dataset (build_input_list).
    :param model_name: Key of config.MODELS.
    :param dataset: Name of the dataset.
    :param modes: Modes to score, e.g. ["original", "full"].
    :param model: The loaded model.
    :param predict: Its prediction function (load_model).
    :param audio_dir: Folder of the audio files on this computer (local_audio_path).
    :param csv_path: Score file of the model and dataset (score_csv_path).
    :param log_path: Log file of the model and dataset (log_csv_path).
    :param run_info: Values of the log row that are the same for the whole run:
        scorer_version, torch_version, cuda_version, cudnn_version, device, weights_sha256,
        model_repo_commit, determinism_check.
    :param device: "cuda" or "cpu".
    :returns: Mode -> Counter of "scored", "skipped" and "error".
    """
    done = read_done_keys(csv_path)
    counts = {mode: Counter() for mode in modes}
    input_samples = MODELS[model_name]["input_samples"]
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    start = time.perf_counter()

    try:
        for number, item in enumerate(inputs.itertuples(index=False), start=1):
            todo = [mode for mode in modes if (mode, item.run, item.file_id) not in done]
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
                        "mode": mode,
                        "run": item.run,
                        "file_id": item.file_id,
                        "label": item.label,
                        "status": "ok",
                        "error": None,
                        "num_samples": None,
                        "score_bonafide": None,
                        "score_spoof": None,
                    }
                    try:
                        if read_error is not None:
                            raise read_error
                        model_input = fit_length(waveform, mode, input_samples)
                        score_bonafide, score_spoof = predict(model, model_input, device)
                        values.update(
                            {
                                "num_samples": waveform.size,
                                "score_bonafide": score_bonafide,
                                "score_spoof": score_spoof,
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
                    f"[{dataset}] {number}/{len(inputs)} files: scored {totals['scored']}, "
                    f"skipped {totals['skipped']}, errors {totals['error']} ({rate:.1f} files/s)",
                    flush=True,
                )
    finally:
        # also on an exception or Ctrl+C: every score row of this run is covered by a log row
        totals = sum(counts.values(), Counter())
        log_values = {
            **run_info,
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": model_name,
            "dataset": dataset,
            "modes": " ".join(modes),
            "n_scored": totals["scored"],
            "n_skipped": totals["skipped"],
            "n_errors": totals["error"],
        }
        append_log_row(log_path, build_log_row(log_values))
    return counts
