"""The checks of run_stage_5.sh (docs/wash_fine_tuning_plan.md, section 9), two commands:

  runs     before the start: washed has the strength 1 and control the strength 0 (settings.json
           of Stage 4), both have trained enough epochs, and the saved epochs (e.g. 5 and 10) are
           there with the right epoch and strength inside the file.
  loading  in the test: the scores (identity, mode original) that the program wrote with a saved
           epoch are the ones of the measurement of the same epoch in Stage 4
           (recordings_with_silence.csv), at most 0.001, and they differ from the ones of epoch 0
           (the weights of the authors), so the saved weights are really used.

Exit code 0 when everything is right, 1 otherwise. Started by run_stage_5.sh.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import EPOCH_FILE, MAP_MODE, MAP_VERSION, SETTINGS_FILE, STATUS_OK

SCORE_LIMIT = 0.001
# the runs of Stage 4 and the strength each must have
RUNS = {"washed": 1.0, "control": 0.0}


def read_epoch_file(path):
    """The epoch and the settings inside a saved epoch (torch only here)."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    return {"epoch": state["epoch"], "strength": state["settings"]["strength"]}


def check_runs(models_dir, results_dir, epochs, read=read_epoch_file):
    """Problems of the runs washed and control (empty list: everything is right)."""
    problems = []
    for run, strength in RUNS.items():
        settings_path = Path(results_dir) / run / SETTINGS_FILE
        if not settings_path.is_file():
            problems.append(f"{run}: {settings_path} is missing")
            continue
        settings = json.loads(settings_path.read_text(encoding="utf-8"))["settings"]
        print(f"{run}: strength {settings['strength']}, {settings['epochs']} epochs", flush=True)
        if settings["strength"] != strength:
            problems.append(f"{run}: strength {settings['strength']}, expected {strength}")
        if settings["epochs"] < max(epochs):
            problems.append(f"{run}: {settings['epochs']} epochs, at least {max(epochs)} needed")
        for epoch in epochs:
            path = Path(models_dir) / run / EPOCH_FILE.format(epoch=epoch)
            if not path.is_file():
                problems.append(f"{run}: {path} is missing")
                continue
            inside = read(path)
            print(f"  {path}: epoch {inside['epoch']}, strength {inside['strength']}", flush=True)
            if inside["epoch"] != epoch or inside["strength"] != strength:
                problems.append(
                    f"{run}: {path} holds epoch {inside['epoch']}, strength {inside['strength']}"
                )
    return problems


def check_loading(scores_path, measured_path, epoch, expected):
    """Problems of the loading check (empty list: everything is right)."""
    scores = pd.read_csv(scores_path, dtype={"file_id": str})
    scores = scores[
        (scores["version"] == MAP_VERSION)
        & (scores["mode"] == MAP_MODE)
        & (scores["status"] == STATUS_OK)
    ].set_index("file_id")["score"]
    measured = pd.read_csv(measured_path, dtype={"file_id": str})
    saved = measured[measured["epoch"] == epoch].set_index("file_id")["score"]
    authors = measured[measured["epoch"] == 0].set_index("file_id")["score"]
    table = pd.DataFrame({"program": scores, "epoch": saved, "authors": authors}).loc[scores.index]
    print(table.round(4).to_string(), flush=True)
    to_saved = float((table["program"] - table["epoch"]).abs().max())
    to_authors = float((table["program"] - table["authors"]).abs().max())
    print(
        f"largest difference to epoch {epoch} of Stage 4: {to_saved:.2e} (at most {SCORE_LIMIT}); "
        f"to epoch 0 (the weights of the authors): {to_authors:.3f}",
        flush=True,
    )
    problems = []
    if len(table) != expected or table.isna().any().any():
        problems.append(f"{len(table)} recordings with all scores, expected {expected}")
    if not to_saved <= SCORE_LIMIT:
        problems.append(f"the scores differ from epoch {epoch} by {to_saved:.2e}")
    if not to_authors > SCORE_LIMIT:
        problems.append("the scores are the ones of the weights of the authors")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runs = commands.add_parser("runs")
    runs.add_argument("--models-dir", required=True, type=Path)
    runs.add_argument("--results-dir", required=True, type=Path)
    runs.add_argument("--epochs", required=True, type=int, nargs="+")
    loading = commands.add_parser("loading")
    loading.add_argument("--scores", required=True, type=Path)
    loading.add_argument("--measured", required=True, type=Path)
    loading.add_argument("--epoch", required=True, type=int)
    loading.add_argument("--expected", required=True, type=int)
    args = parser.parse_args(argv)
    if args.command == "runs":
        problems = check_runs(args.models_dir, args.results_dir, args.epochs)
    else:
        problems = check_loading(args.scores, args.measured, args.epoch, args.expected)
    print("OK" if not problems else "NOT OK:\n  " + "\n  ".join(problems), flush=True)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
