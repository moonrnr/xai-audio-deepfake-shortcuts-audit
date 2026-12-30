"""Check of the training program of Stage 4 (docs/wash_fine_tuning_plan.md, sections 8.1 and 8.2) on
the pod, a few minutes: 32 bona fide and 32 spoof recordings of train_5160, 3 epochs, in its own
folders (outputs/wash_fine_tuning/check_training/<time>/, nothing in results/). Three runs:
"penalty" (strength 1), "no_penalty" (strength 0) and "stopped" (strength 1, stopped after epoch 1
and continued with the same command).

  1. The first step of "penalty" and "no_penalty" has the same recordings and cross-entropy.
  2. With the penalty the silence share is lower after epoch 3 than before the training
     (evaluation mode, the same 64 recordings).
  3. "stopped" continues with epoch 2: epochs 1-3 once each in steps.csv; its weights are
     compared with the ones of "penalty" (shown, not a rule).
  4. BatchNorm stored: its mean values are the same as before the training, other weights have
     changed.
  5. The saved model of epoch 3, loaded again, gives the same scores as the model in memory.

At the end "OK" or what is wrong; exit code 0 or 1. Started by check_training.sh.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from wash_fine_tuning import __version__
from wash_fine_tuning.config import (
    DEFAULT_MODEL_REPO,
    DEFAULT_TRAINING_AUDIO_DIR,
    EPOCH_FILE,
    INPUT_SAMPLES,
    MODEL,
)
from wash_fine_tuning.model.load_aasist_model import load_aasist_model
from wash_fine_tuning.training.batch_arrays import batch_arrays
from wash_fine_tuning.training.parse_training_arguments import (
    parse_training_arguments,
    run_settings,
)
from wash_fine_tuning.training.penalty_forward import penalty_forward
from wash_fine_tuning.training.penalty_matrices import penalty_matrices
from wash_fine_tuning.training.run_files import check_settings, run_paths
from wash_fine_tuning.training.train_recordings import train_recordings
from wash_fine_tuning.training.train_run import train_run
from wash_fine_tuning.training.valid_mean import valid_mean

RECORDINGS = "results/wash_fine_tuning/19a_wash_lists_output/train_5160.csv"
PER_LABEL = 32
EPOCHS = 3
BATCH = 16  # recordings per forward pass in the measurements
CHECK_DIR = Path("outputs/wash_fine_tuning/check_training")
TOLERANCE = 1e-6  # largest allowed difference of a cross-entropy or a score


def run(folder, name, strength, options, stop_after=None):
    """One run of the training program, as its command does it; returns the model."""
    args = parse_training_arguments(
        [
            *("--recordings", RECORDINGS, "--run", name, "--epochs", str(EPOCHS)),
            *("--strength", str(strength), "--limit", str(options.per_label)),
            *("--models-dir", str(folder / "models"), "--results-dir", str(folder / "results")),
            *("--device", options.device, "--audio-dir", str(options.audio_dir)),
            *("--model-repo", str(options.model_repo)),
        ]
    )
    settings = run_settings(args)
    paths = run_paths(args.models_dir, args.results_dir, args.run)
    recordings = train_recordings(args.recordings, args.limit)
    check_settings(paths["settings"], settings, __version__)
    print(f"\n--- run {name}: strength {strength}, stop after {stop_after}", flush=True)
    return train_run(args, settings, recordings, paths, stop_after=stop_after), paths, args


def measure(model, inputs, matrices, silent):
    """Scores and mean silence share of the recordings in evaluation mode (the mode is put
    back)."""
    import torch

    states = {module: module.training for module in model.modules()}
    model.eval()
    scores, shares, empty = [], [], []
    for start in range(0, len(inputs), BATCH):
        part = slice(start, start + BATCH)
        result = penalty_forward(model, inputs[part], matrices, silent[part])
        scores.append(result["scores"].detach().double().cpu().numpy())
        shares.append(result["shares"].detach().double().cpu())
        empty.append(result["empty"].cpu())
    for module, training in states.items():
        module.training = training
    share, _ = valid_mean(torch.cat(shares), torch.cat(empty))
    return np.concatenate(scores), float(share)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-label", type=int, default=PER_LABEL)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_TRAINING_AUDIO_DIR)
    parser.add_argument("--model-repo", type=Path, default=DEFAULT_MODEL_REPO)
    parser.add_argument("--check-dir", type=Path, default=CHECK_DIR)
    options = parser.parse_args(argv)
    import torch

    folder = options.check_dir / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    print(f"check of the training, wash-fine-tuning {__version__}, folders in {folder}", flush=True)
    problems = []

    penalty_model, penalty_paths, args = run(folder, "penalty", 1.0, options)
    no_penalty_model, no_penalty_paths, _ = run(folder, "no_penalty", 0.0, options)
    run(folder, "stopped", 1.0, options, stop_after=1)
    stopped_steps = pd.read_csv(
        run_paths(folder / "models", folder / "results", "stopped")["steps"]
    )
    epochs_after_stop = sorted(set(stopped_steps["epoch"]))
    stopped_model, stopped_paths, _ = run(folder, "stopped", 1.0, options)

    # the recordings of the check and the model of the authors for the measurements
    recordings = train_recordings(RECORDINGS, options.per_label)
    authors = load_aasist_model(args.model_repo, MODEL, args.device)
    prepared = penalty_matrices(authors, INPUT_SAMPLES)
    arrays = batch_arrays(recordings, args.audio_dir, prepared["grid"])
    inputs = torch.as_tensor(arrays["inputs"], device=args.device)
    matrices, silent = prepared["matrices"], arrays["silent"]

    print("\n=== results")
    steps = {
        name: pd.read_csv(paths["steps"], dtype={"first_file_id": str})
        for name, paths in (("penalty", penalty_paths), ("no_penalty", no_penalty_paths))
    }
    for name, table in steps.items():
        per_epoch = table.groupby("epoch").agg(
            steps=("step", "size"),
            cross_entropy=("cross_entropy", "mean"),
            silence_share=("silence_share", "mean"),
            empty_maps=("empty_maps", "sum"),
            seconds=("seconds", "sum"),
        )
        print(f"\n{name}, mean per epoch (training mode):\n{per_epoch.round(4).to_string()}")

    # 1. the first step of both runs
    first = {name: table.iloc[0] for name, table in steps.items()}
    same_ids = first["penalty"]["first_file_id"] == first["no_penalty"]["first_file_id"]
    ce_difference = abs(first["penalty"]["cross_entropy"] - first["no_penalty"]["cross_entropy"])
    print(
        f"\n1. first step: first recording {first['penalty']['first_file_id']} / "
        f"{first['no_penalty']['first_file_id']}, cross-entropy "
        f"{first['penalty']['cross_entropy']:.6f} / {first['no_penalty']['cross_entropy']:.6f} "
        f"(difference {ce_difference:.2e})"
    )
    if not same_ids or not ce_difference <= TOLERANCE:
        problems.append("1. the first step of the two runs is not the same")

    # 2. the silence share before and after, evaluation mode
    authors_scores, share_before = measure(authors, inputs, matrices, silent)
    penalty_scores, share_after = measure(penalty_model, inputs, matrices, silent)
    _, share_no_penalty = measure(no_penalty_model, inputs, matrices, silent)
    print(
        f"2. mean silence share (evaluation mode, {len(recordings)} recordings): before "
        f"{100 * share_before:.2f} %, after {EPOCHS} epochs with the penalty "
        f"{100 * share_after:.2f} %, without the penalty {100 * share_no_penalty:.2f} %"
    )
    if not share_after < share_before:
        problems.append("2. the silence share did not fall with the penalty")

    # 3. the stopped run
    stopped_table = pd.read_csv(stopped_paths["steps"])
    counts = stopped_table.groupby("epoch").size()
    penalty_counts = steps["penalty"].groupby("epoch").size()
    weight_difference = max(
        float((a - b).abs().max())
        for a, b in zip(
            stopped_model.state_dict().values(), penalty_model.state_dict().values(), strict=True
        )
        if a.is_floating_point()
    )
    print(
        f"3. stopped run: epochs after the stop {epochs_after_stop}, after continuing "
        f"{counts.to_dict()} steps per epoch; largest weight difference to the run penalty "
        f"{weight_difference:.2e} (shown, not a rule)"
    )
    if epochs_after_stop != [1] or not counts.equals(penalty_counts):
        problems.append("3. the stopped run did not continue with epoch 2 or has rows twice")

    # 4. BatchNorm stored: mean values unchanged, other weights changed
    authors_state, penalty_state = authors.state_dict(), penalty_model.state_dict()
    running = [key for key in authors_state if key.endswith(("running_mean", "running_var"))]
    running_changed = [
        key for key in running if not torch.equal(authors_state[key], penalty_state[key])
    ]
    learned = [
        key
        for key, value in authors_state.items()
        if value.is_floating_point() and key not in running
    ]
    learned_changed = [
        key for key in learned if not torch.equal(authors_state[key], penalty_state[key])
    ]
    print(
        f"4. BatchNorm stored: {len(running)} stored mean values, {len(running_changed)} changed; "
        f"{len(learned_changed)} of {len(learned)} other weights changed"
    )
    if running_changed or not learned_changed:
        problems.append("4. BatchNorm values changed or no weight changed")

    # 5. the saved model of epoch 3 loaded again
    reloaded = load_aasist_model(args.model_repo, MODEL, args.device)
    state = torch.load(
        penalty_paths["models"] / EPOCH_FILE.format(epoch=EPOCHS),
        map_location=args.device,
        weights_only=True,
    )
    reloaded.load_state_dict(state["model"], strict=True)
    reloaded_scores, _ = measure(reloaded, inputs, matrices, silent)
    score_difference = float(np.abs(reloaded_scores - penalty_scores).max())
    print(
        f"5. scores of the saved model of epoch {EPOCHS} loaded again: largest difference "
        f"{score_difference:.2e} (at most {TOLERANCE}); scores changed by the training up to "
        f"{float(np.abs(penalty_scores - authors_scores).max()):.3f}"
    )
    if not score_difference <= TOLERANCE:
        problems.append("5. the saved model gives other scores")

    print("\nOK" if not problems else "\nNOT OK:\n  " + "\n  ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
