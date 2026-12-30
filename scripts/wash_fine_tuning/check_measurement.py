"""Check of the measurement on dev_2000 (docs/wash_fine_tuning_plan.md, sections 8.2 and 8.3) on the
pod, a few minutes, in its own folders (outputs/wash_fine_tuning/check_measurement/<time>/,
nothing in results/).

  a) 32 bona fide and 32 spoof recordings of dev_2000, the model of the authors: the scores with
     and without silence and the silence shares of the measurement are the same as the ones of
     the existing program (python -m wash_fine_tuning --parts scores maps --maps grad_cam, mode
     original) and of the functions of notebook 19d (mass_table): at most 0.001 for a score and
     0.1 percentage points for a share.
  b) A short training (64 recordings of train_5160, 2 epochs, strength 1) with the measurement
     (the 64 recordings of a) gives the same weights as without it: at most 1e-5; the difference
     of two equal runs without the measurement is shown next to it (the GPU is not repeatable bit
     for bit).
  c) The complete measurement of epoch 0 on all 2,000 recordings: its time and its row of
     measurements.csv (the dependence is not shown).

At the end "OK" or what is wrong; exit code 0 or 1. Started by check_measurement.sh.
"""

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from main_study_scorer.models.set_determinism import set_determinism
from notebook_utils.wash.mass_table import mass_table
from wash_fine_tuning import __version__
from wash_fine_tuning.config import (
    DEFAULT_MODEL_REPO,
    DEFAULT_TRAINING_AUDIO_DIR,
    INPUT_SAMPLES,
    MAP_MODE,
    MEASURE_SUBSET,
    MODEL,
    MODEL_NAME,
)
from wash_fine_tuning.model.load_aasist_model import load_aasist_model
from wash_fine_tuning.training.measure_epoch import measure_epoch
from wash_fine_tuning.training.measure_recordings import measure_recordings
from wash_fine_tuning.training.measurement_data import measurement_data
from wash_fine_tuning.training.parse_training_arguments import (
    parse_training_arguments,
    run_settings,
)
from wash_fine_tuning.training.penalty_matrices import penalty_matrices
from wash_fine_tuning.training.run_files import check_settings, run_paths
from wash_fine_tuning.training.train_recordings import train_recordings
from wash_fine_tuning.training.train_run import train_run

LISTS = Path("results/wash_fine_tuning/19a_wash_lists_output")
DEV = LISTS / "dev_2000.csv"
TRAIN = LISTS / "train_5160.csv"
PER_LABEL = 32
EPOCHS = 2
CHECK_DIR = Path("outputs/wash_fine_tuning/check_measurement")
SCORE_LIMIT = 0.001  # a)
SHARE_LIMIT_PP = 0.1  # a)
WEIGHT_LIMIT = 1e-5  # b)


def compare_with_the_program(options, folder, model, matrices, grid):
    """a) The measurement and the existing program on the same 64 recordings."""
    program_dir = folder / "program"
    command = [
        sys.executable,
        "-m",
        "wash_fine_tuning",
        *("--recordings", str(DEV), "--parts", "scores", "maps", "--maps", "grad_cam"),
        *("--limit", str(options.per_label), "--audio-dir", str(options.audio_dir)),
        *("--model-repo", str(options.model_repo), "--output-dir", str(program_dir)),
        *("--raw-dir", str(folder / "program_raw"), "--device", options.device),
    ]
    print("\na) the existing program:", " ".join(command[1:]), flush=True)
    finished = subprocess.run(command, capture_output=True, text=True)
    if finished.returncode != 0:
        print(finished.stdout[-3000:], finished.stderr[-3000:])
        return None, ["a) the existing program failed"]

    recordings = train_recordings(DEV, options.per_label, MEASURE_SUBSET)
    data = measurement_data(recordings, options.audio_dir, grid)
    new = measure_recordings(model, data, matrices, options.device)
    new_table = recordings[["file_id", "label"]].assign(
        score_with_new=new["score_with"],
        score_without_new=new["score_without"],
        share_new_pct=100 * new["silence_share"],
    )
    scores = pd.read_csv(
        program_dir / MODEL_NAME / f"{MODEL_NAME}_scores.csv", dtype={"file_id": str}
    )
    scores = scores[scores["mode"] == MAP_MODE].pivot(
        index="file_id", columns="version", values="score"
    )
    shares = mass_table(
        recordings,
        program_dir / MODEL_NAME / "grad_cam_main_original",
        MODEL_NAME,
        options.audio_dir,
    ).set_index("file_id")["mass_pct"]
    table = new_table.set_index("file_id").join(
        scores.rename(columns={"identity": "score_with_old", "trim_both": "score_without_old"})
    )
    table = table.join(shares.rename("share_old_pct"))
    largest = {
        "score with silence": float(
            (table["score_with_new"] - table["score_with_old"]).abs().max()
        ),
        "score without silence": float(
            (table["score_without_new"] - table["score_without_old"]).abs().max()
        ),
        "silence share (pp)": float((table["share_new_pct"] - table["share_old_pct"]).abs().max()),
    }
    problems = []
    for name, value in largest.items():
        limit = SHARE_LIMIT_PP if "share" in name else SCORE_LIMIT
        print(f"   largest difference of the {name}: {value:.2e} (at most {limit})")
        if not value <= limit or table.isna().any().any():
            problems.append(f"a) the {name} differs by {value:.2e} or a value is missing")
    return recordings, problems


def train(options, folder, name, measure_path=None):
    """b) One short training (strength 1); returns the weights of its last epoch."""
    argv = [
        *("--recordings", str(TRAIN), "--run", name, "--epochs", str(EPOCHS), "--strength", "1"),
        *("--limit", str(options.per_label), "--device", options.device),
        *("--audio-dir", str(options.audio_dir), "--model-repo", str(options.model_repo)),
        *("--models-dir", str(folder / "models"), "--results-dir", str(folder / "results")),
    ]
    if measure_path is not None:
        argv += ["--measure", str(measure_path)]
    args = parse_training_arguments(argv)
    settings = run_settings(args)
    paths = run_paths(args.models_dir, args.results_dir, args.run)
    check_settings(paths["settings"], settings, __version__)
    measure = None if measure_path is None else train_recordings(measure_path, None, MEASURE_SUBSET)
    print(f"\n--- training {name}, measurement: {measure_path}", flush=True)
    model = train_run(args, settings, train_recordings(TRAIN, options.per_label), paths, measure)
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def largest_weight_difference(first, second):
    return max(
        float((first[key] - second[key]).abs().max())
        for key in first
        if first[key].is_floating_point()
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-label", type=int, default=PER_LABEL)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_TRAINING_AUDIO_DIR)
    parser.add_argument("--model-repo", type=Path, default=DEFAULT_MODEL_REPO)
    parser.add_argument("--check-dir", type=Path, default=CHECK_DIR)
    parser.add_argument("--full", type=Path, default=DEV, help="list of c)")
    options = parser.parse_args(argv)

    folder = options.check_dir / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    print(
        f"check of the measurement, wash-fine-tuning {__version__}, folders in {folder}", flush=True
    )
    set_determinism()
    model = load_aasist_model(options.model_repo, MODEL, options.device)
    prepared = penalty_matrices(model, INPUT_SAMPLES)
    matrices, grid = prepared["matrices"], prepared["grid"]

    recordings, problems = compare_with_the_program(options, folder, model, matrices, grid)
    if recordings is None:
        print("\nNOT OK:\n  " + "\n  ".join(problems))
        return 1

    # b) the same weights with and without the measurement
    measure_path = folder / "measure_list.csv"
    recordings.to_csv(measure_path, index=False)
    with_measurement = train(options, folder, "with_measurement", measure_path)
    without = train(options, folder, "without_measurement")
    without_again = train(options, folder, "without_measurement_again")
    difference = largest_weight_difference(with_measurement, without)
    reference = largest_weight_difference(without, without_again)
    print(
        f"\nb) largest weight difference with / without the measurement: {difference:.2e} (at "
        f"most {WEIGHT_LIMIT}); two equal runs without it: {reference:.2e}"
    )
    if not difference <= WEIGHT_LIMIT:
        problems.append(f"b) the measurement changes the weights by {difference:.2e}")

    # c) the complete measurement of epoch 0
    full = train_recordings(options.full, None, MEASURE_SUBSET)
    print(f"\nc) measurement of epoch 0 on {len(full)} recordings of {options.full}", flush=True)
    data = measurement_data(full, options.audio_dir, grid)
    paths = run_paths(folder / "models", folder / "results", "epoch_0")
    row = measure_epoch(model, 0, data, matrices, paths, options.device)
    print(pd.DataFrame([row]).round(4).to_string(index=False))
    if row["recordings"] != len(full) or not np.isfinite(row["eer_pct"]):
        problems.append("c) the measurement of epoch 0 is not complete")

    print("\nOK" if not problems else "\nNOT OK:\n  " + "\n  ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
