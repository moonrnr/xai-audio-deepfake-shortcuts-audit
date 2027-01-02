"""Check of the penalty of Stage 4 (docs/wash_fine_tuning_plan.md, section 8.1) on the pod, with the
first 8 bona fide and 8 spoof recordings of dev_2000. Nothing is saved.

  a) Same map: the Grad-CAM map and its silence share of the explainer (compute_map, one recording,
     through the STFT and back) and of penalty_forward (a batch of 16, the input directly), the
     model in evaluation mode. Largest difference of a cell in % of the largest cell of the old map
     (at most 1 %) and of the silence share (at most 0.1 percentage points).
  c) Time of one training step and the largest GPU memory for a batch of 16, with and without the
     penalty (on a copy of the model).
  b) Learning works: 20 steps with only the penalty as loss (Adam, learning rate 0.00001) on the 16
     recordings; the mean silence share (measured in evaluation mode) must fall.

b) and c) use the mode of the training: Dropout on, BatchNorm with its stored values (its weights
may learn). Warnings of torch (e.g. an operation without a deterministic version) are printed once
each. At the end "OK" or what is wrong; exit code 0 or 1.

Started by check_penalty.sh from the project folder (PYTHONPATH=src).
"""

import argparse
import copy
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from main_study_explainer.processing.compute_map import compute_map
from main_study_runner.recordings.select_recordings import select_recordings
from main_study_scorer.models.set_determinism import set_determinism
from main_study_scorer.provenance.git_commit import git_commit
from notebook_utils.wash.map_difference import map_difference
from wash_fine_tuning import __version__
from wash_fine_tuning.config import DEFAULT_MODEL_REPO, MODEL, REPO_COMMIT
from wash_fine_tuning.maps.recording_context import recording_context
from wash_fine_tuning.model.load_aasist_model import load_aasist_model
from wash_fine_tuning.training.batch_arrays import batch_arrays
from wash_fine_tuning.training.map_silence_share import map_silence_share
from wash_fine_tuning.training.penalty_forward import penalty_forward
from wash_fine_tuning.training.penalty_matrices import penalty_matrices

RECORDINGS = Path("results/wash_fine_tuning/19a_wash_lists_output/dev_2000.csv")
AUDIO_DIR = Path("/workspace/data/wash_fine_tuning/modified_files")
PER_LABEL = 8
MAP_LIMIT_PCT = 1.0  # a): largest difference of a cell, in % of the largest cell of the map
SHARE_LIMIT_PP = 0.1  # a): largest difference of the silence share, percentage points
STEPS = 20  # b)
LEARNING_RATE = 1e-5  # b)
TIMED_STEPS = 5  # c): steps timed after 2 steps that are not timed
LABEL_INDEX = {"spoof": 0, "bonafide": 1}  # the logits are [spoof, bona fide]


def training_mode(model):
    """Dropout on, BatchNorm with its stored values (its weights may still learn)."""
    import torch

    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    return model


def mean_share(model, inputs, matrices, silent):
    """Mean silence share of the batch in evaluation mode (the mode is put back)."""
    was_training = model.training
    model.eval()
    share = float(penalty_forward(model, inputs, matrices, silent)["shares"].mean())
    if was_training:
        training_mode(model)
    return share


def check_same_map(model, recordings, arrays, inputs, matrices, audio_dir, device):
    """a) The maps and shares of the explainer and of penalty_forward, evaluation mode."""
    model.eval()
    new = penalty_forward(model, inputs, matrices, arrays["silent"])
    new_maps = new["maps"].detach().double().cpu().numpy()
    new_shares = new["shares"].detach().double().cpu().numpy()
    rows = []
    for k, recording in enumerate(recordings.itertuples(index=False)):
        context = recording_context(
            model, recording.dataset, recording.file_id, audio_dir, device, with_noise=False
        )
        old_map = compute_map("grad_cam", "grad_cam", None, context)["map"]
        old_share = float(
            map_silence_share(
                np.nan_to_num(old_map), matrices_identity(old_map), arrays["silent"][k]
            )["shares"]
        )
        empty = matrices["cells"] == 0
        difference = map_difference(np.where(empty, np.nan, new_maps[k]), old_map)
        rows.append(
            {
                "file_id": recording.file_id,
                "label": recording.label,
                "cell_difference_pct": difference["difference_pct"],
                "same_empty": difference["same_empty"],
                "share_old_pct": 100 * old_share,
                "share_new_pct": 100 * new_shares[k],
                "score_old": context["score_recording"],
                "score_new": float(new["scores"][k]),
            }
        )
    table = pd.DataFrame(rows)
    table["share_difference_pp"] = (table["share_new_pct"] - table["share_old_pct"]).abs()
    return table


def matrices_identity(grid_map):
    """Matrices that leave a map that is already on the grid as it is (for the old map)."""
    rows, columns = grid_map.shape
    return {"rows": np.eye(rows), "columns": np.eye(columns), "cells": np.ones((rows, columns))}


def timed_steps(model, inputs, targets, matrices, silent, with_penalty):
    """c) Mean seconds of one training step and the largest GPU memory in MB."""
    import torch

    model = training_mode(copy.deepcopy(model))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds = []
    for step in range(2 + TIMED_STEPS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad()
        if with_penalty:
            result = penalty_forward(model, inputs, matrices, silent)
            loss = torch.nn.functional.cross_entropy(result["logits"], targets)
            loss = loss + result["shares"].mean()
        else:
            _, logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 2:
            seconds.append(time.perf_counter() - start)
    memory_mb = torch.cuda.max_memory_allocated() / 1e6
    del model, optimizer
    torch.cuda.empty_cache()
    return float(np.mean(seconds)), memory_mb


def learn_with_penalty(model, inputs, matrices, silent):
    """b) STEPS steps with only the penalty as loss; the mean share before and after (in memory)."""
    import torch

    model = training_mode(copy.deepcopy(model))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    before = mean_share(model, inputs, matrices, silent)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = penalty_forward(model, inputs, matrices, silent)["shares"].mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    after = mean_share(model, inputs, matrices, silent)
    return before, after, losses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recordings", default=RECORDINGS, type=Path)
    parser.add_argument("--audio-dir", default=AUDIO_DIR, type=Path)
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO, type=Path)
    parser.add_argument("--device", default="cuda", choices=["cuda"])
    args = parser.parse_args(argv)

    problems = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        set_determinism()
        import torch

        commit = git_commit(args.model_repo)
        if commit != REPO_COMMIT:
            print(f"{args.model_repo} is at {commit}, expected {REPO_COMMIT}")
            return 1
        model = load_aasist_model(args.model_repo, MODEL, args.device)
        recordings = pd.read_csv(args.recordings, dtype={"file_id": str})
        recordings = select_recordings(
            recordings, list(dict.fromkeys(recordings["dataset"])), PER_LABEL
        )
        print(
            f"wash-fine-tuning {__version__}, torch {torch.__version__}, "
            f"{torch.cuda.get_device_name()}: {len(recordings)} recordings of {args.recordings}"
        )
        prepared = penalty_matrices(model, 64600)
        matrices = prepared["matrices"]
        arrays = batch_arrays(recordings, args.audio_dir, prepared["grid"])
        inputs = torch.as_tensor(arrays["inputs"], device=args.device)
        targets = torch.as_tensor(
            [LABEL_INDEX[label] for label in recordings["label"]], device=args.device
        )

        print("\na) Same map (evaluation mode): explainer (one recording) and penalty_forward (16)")
        same = check_same_map(
            model, recordings, arrays, inputs, matrices, args.audio_dir, args.device
        )
        with pd.option_context("display.width", 140, "display.max_columns", 20):
            print(same.round(4).to_string(index=False))
        largest_cell = same["cell_difference_pct"].max()
        largest_share = same["share_difference_pp"].max()
        print(f"largest difference of a cell: {largest_cell:.4f} % (at most {MAP_LIMIT_PCT} %)")
        print(
            f"largest difference of the share: {largest_share:.4f} pp (at most {SHARE_LIMIT_PP} pp)"
        )
        if not largest_cell <= MAP_LIMIT_PCT:
            problems.append(f"a) a cell differs by {largest_cell:.4f} %")
        if not largest_share <= SHARE_LIMIT_PP:
            problems.append(f"a) a share differs by {largest_share:.4f} pp")
        if not same["same_empty"].all():
            problems.append("a) the empty cells are not in the same places")

        print("\nc) One training step, batch of 16 (Dropout on, BatchNorm with stored values)")
        for with_penalty in (False, True):
            seconds, memory_mb = timed_steps(
                model, inputs, targets, matrices, arrays["silent"], with_penalty
            )
            name = "with the penalty   " if with_penalty else "without the penalty"
            print(f"{name}: {seconds:.3f} s per step, largest GPU memory {memory_mb:.0f} MB")

        print(f"\nb) {STEPS} steps with only the penalty (Adam, learning rate {LEARNING_RATE})")
        before, after, losses = learn_with_penalty(model, inputs, matrices, arrays["silent"])
        print(f"loss of the steps: {' '.join(f'{100 * loss:.2f}' for loss in losses)} (%)")
        print(
            f"mean silence share in evaluation mode: before {100 * before:.2f} %, "
            f"after {100 * after:.2f} %"
        )
        if not after < before:
            problems.append(
                f"b) the mean share did not fall ({100 * before:.2f} -> {100 * after:.2f} %)"
            )

    messages = list(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in caught))
    print(f"\nWarnings ({len(messages)}, each once):")
    for message in messages:
        print(f"  {message}")
    print("\nOK" if not problems else "\nNOT OK:\n  " + "\n  ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
