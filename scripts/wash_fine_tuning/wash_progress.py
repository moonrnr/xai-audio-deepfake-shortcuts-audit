"""Progress of a run of wash_fine_tuning, for the scripts next to it. Only reads files.

Started by run_wash.sh, the common part of the run scripts next to it (run_stage_2.sh, ...), with
the settings of the script (project folder as the current folder, PYTHONPATH=src); the list,
parts, maps and folders come from the options, the model name from wash_fine_tuning.config:
  watch    draws the progress again every --refresh seconds, until it is stopped or the script
           that started it is gone
  summary  the summary at the end; exit code 1 if maps or scores are missing

It reads the list of recordings, the map folders, the map log and the score file of AASIST-L,
and the run log of the script (where the model is loading or the scores are computed). The
progress is only drawn on the screen, never written to a file. The general parts (bar, times,
map counts, errors) come from scripts/xai_maps/xai_progress.py (run 03).
"""

import argparse
import csv
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xai_maps"))

from xai_progress import (  # noqa: E402
    STOP_LINE,
    bar_text,
    clock_text,
    duration_text,
    error_text,
    estimate_seconds,
    log_means,
    model_state,
    open_errors,
    polish_time,
    read_log,
    show,
)

from main_study_runner.recordings.select_recordings import select_recordings  # noqa: E402
from wash_fine_tuning.config import (  # noqa: E402
    BACKGROUNDS,
    MODEL_NAME,
    MODES,
    STATUS_OK,
    VERSIONS,
)
from wash_fine_tuning.maps.map_jobs import map_jobs  # noqa: E402
from wash_fine_tuning.output.map_folder import map_folder  # noqa: E402

# seconds per map of AASIST-L in the first measurements on the GPU (plan, section 6), used for a
# method until this run has its own rows "ok" in the map log (log_means: "ig_200" counts as "ig")
DEFAULT_SECONDS = {"grad_cam": 0.02, "ig": 4.03, "feature_ablation": 4.19}
METHOD_TEXT = {"grad_cam": "Grad-CAM", "ig": "IG", "feature_ablation": "feature_ablation"}


def read_list(path, limit):
    """The recordings of the run, chosen as the program chooses them (--limit per dataset and
    label, in the order of the list)."""
    recordings = pd.read_csv(path, dtype={"file_id": str})
    return select_recordings(recordings, list(dict.fromkeys(recordings["dataset"])), limit)


def start_lines(run_log):
    """The lines of the run log since its last line "=== ... start" (the lines of this start)."""
    path = Path(run_log)
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    starts = [k for k, line in enumerate(lines) if line.startswith("===") and "  start " in line]
    return lines[starts[-1] :] if starts else []


def run_phase(lines, model, parts):
    """Where the program of this start is (lines: start_lines): "loading" (before the line
    "<model> loaded:"), "scores" (with the part scores: before the line "scores: written" or
    "scores: ... skipped") or "maps". A run without the part scores goes from "loading" straight
    to "maps"."""
    if not any(line.startswith(f"{model} loaded:") for line in lines):
        return "loading"
    if "scores" in parts and not any(
        line.startswith("scores: written")
        or (line.startswith("scores:") and line.endswith("skipped"))
        for line in lines
    ):
        return "scores"
    return "maps"


def scores_ok(path):
    """Number of rows with status ok in the score file (0 if there is none yet)."""
    if not Path(path).is_file():
        return 0
    with open(path, encoding="utf-8", newline="") as file:
        return sum(row["status"] == STATUS_OK for row in csv.DictReader(file))


def current_recording(recordings, rows, folders, complete_ids):
    """The recording that the program works on: the recording of the last log row, or the next one
    when that row is its last map; from there the first recording without all its maps (also when
    the program has gone back to the start of the list). None if all maps are there."""
    file_ids = list(recordings["file_id"])
    start = 0
    if rows and rows[-1]["file_id"] in file_ids:
        last = rows[-1]
        start = file_ids.index(last["file_id"])
        name = "_".join(
            p for p in (last["map"], last["background"], last["grid"], last["mode"]) if p
        )
        if name == [folder for names in folders.values() for folder in names][-1]:
            start += 1
    for k in [*range(start, len(file_ids)), *range(start)]:
        if file_ids[k] not in complete_ids:
            return recordings.iloc[k]
    return None


def program_folders(maps, backgrounds):
    """Method -> names of its map folders, the maps of the program (map_jobs, map_folder)."""
    folders = {}
    for method, name, background in map_jobs(maps, backgrounds):
        folders.setdefault(method, []).append(map_folder(name, background))
    return folders


def collect(args):
    """State of the run: the maps of every dataset, the log rows, the errors, the scores."""
    recordings = read_list(args.recordings, args.limit)
    model_dir = Path(args.output_dir) / MODEL_NAME
    folders = program_folders(args.maps, args.backgrounds)
    total = model_state(model_dir, list(recordings["file_id"]), folders)
    datasets = {
        dataset: model_state(model_dir, list(part["file_id"]), folders)
        for dataset, part in recordings.groupby("dataset", sort=False)
    }
    log_path = model_dir / f"{MODEL_NAME}_explainer_log.csv"
    rows = read_log(log_path)
    lines = start_lines(args.run_log)
    return {
        "recordings": recordings,
        "total": total,
        "datasets": datasets,
        "rows": rows,
        "means": {**DEFAULT_SECONDS, **log_means(rows)},
        "errors": open_errors(rows, model_dir, total["complete_ids"]),
        "log_changed": log_path.stat().st_mtime if log_path.is_file() else None,
        "next": current_recording(recordings, rows, folders, total["complete_ids"]),
        "scores_ok": scores_ok(model_dir / f"{MODEL_NAME}_scores.csv"),
        "scores_expected": len(recordings) * len(VERSIONS) * len(MODES),
        "phase": run_phase(lines, MODEL_NAME, args.parts),
        # the program stopped before the start (a missing file, another commit, ...)
        "stop_messages": [line for line in lines if line.startswith("wash-fine-tuning: error")],
    }


def table_lines(state, maps, phase):
    """Table of the datasets: recordings with all maps, maps per method, status."""
    current = state["next"]["dataset"] if state["next"] is not None and phase == "maps" else None
    header = f"   {'dataset':<22}{'recordings':>11}" + "".join(
        f"{METHOD_TEXT[method]:>19}" for method in maps
    )
    lines = [header + "   status"]
    seen_current = False
    for number, (dataset, part) in enumerate(state["datasets"].items(), start=1):
        if part["done"] == part["expected"]:
            status = "done"
        elif dataset == current:
            status, seen_current = "running", True
        elif current is None or seen_current:
            status = "waiting"
        else:
            status = "incomplete"
        counts = "".join(
            f"{part['done'][method]}/{part['expected'][method]}".rjust(19) for method in maps
        )
        recordings = f"{part['complete']}/{part['total']}"
        lines.append(f"{number}. {dataset:<22}{recordings:>11}{counts}   {status}")
    return lines


def now_text(state, phase):
    """What the program does now."""
    if phase == "loading":
        return "loading the model (a few minutes)"
    if phase == "scores":
        return "computing the scores"
    if state["next"] is None:
        return "all maps are there"
    recording = state["next"]
    number = recording.name + 1  # the index of the list is 0, 1, ...
    selection = f", {recording['selection']}" if "selection" in recording else ""
    return (
        f"recording {number} of {len(state['recordings'])}: {recording['file_id']} "
        f"({recording['dataset']}{selection})"
    )


def scores_text(state, args, phase):
    """State of the part scores."""
    if "scores" not in args.parts:
        return "not computed in this run"
    if state["scores_ok"] == state["scores_expected"] and phase != "scores":
        return f"done ({state['scores_ok']} of {state['scores_expected']} rows)"
    if phase == "loading":
        return "waiting (the model is loading)"
    return f"running ({state['scores_expected']} rows)"


def render_progress(state, args, now_seconds):
    """Lines of the progress screen."""
    now = polish_time(datetime.fromtimestamp(now_seconds, timezone.utc))
    total = state["total"]
    done, expected = sum(total["done"].values()), sum(total["expected"].values())
    share = 100 * done / expected if expected else 100
    remaining = {method: total["expected"][method] - total["done"][method] for method in args.maps}
    seconds = estimate_seconds(remaining, state["means"], 0)
    end = polish_time(datetime.fromtimestamp(now_seconds + seconds, timezone.utc))
    changed = state["log_changed"]
    last = f"{duration_text(now_seconds - changed)} ago" if changed else "no map yet"
    phase = state["phase"]
    lines = [
        f"{args.title}, {now:%H:%M:%S}",
        args.description,
        "",
        f"{bar_text(done, expected)} {done} of {expected} maps ({int(share)}%)",
        f"Now:       {now_text(state, phase)}",
        f"Time left: about {duration_text(seconds)}, end about {clock_text(end, now)} (estimate)",
        f"Last map:  {last}",
        f"Scores:    {scores_text(state, args, phase)}",
        "",
    ]
    lines += table_lines(state, args.maps, phase)
    lines += ["", f"Errors: {len(state['errors'])}"]
    lines += [error_text(row) for row in state["errors"][-5:]]
    lines += ["", STOP_LINE]
    return lines


def run_watch(args):
    """Draws the progress again every args.refresh seconds until it gets SIGTERM, Ctrl+C, or until
    the script that started it is gone (then its parent process changes)."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    parent = os.getppid()
    try:
        while os.getppid() == parent:
            show(render_progress(collect(args), args, time.time()))
            end = time.time() + args.refresh
            while time.time() < end and os.getppid() == parent:
                time.sleep(min(1.0, args.refresh))
    except KeyboardInterrupt:
        return 130
    return 0


def summary_lines(state, args, now_seconds):
    """Lines of the summary at the end, and whether everything is there."""
    now = polish_time(datetime.fromtimestamp(now_seconds, timezone.utc))
    total = state["total"]
    done, expected = sum(total["done"].values()), sum(total["expected"].values())
    scores_done = "scores" not in args.parts or state["scores_ok"] == state["scores_expected"]
    finished = done == expected and scores_done
    computing = sum(float(row["seconds"]) for row in state["rows"] if row["seconds"])
    lines = [f"{args.title}, {now:%H:%M:%S}", args.description, ""]
    lines.append(f"{'Finished' if finished else 'Not finished'}: {done} of {expected} maps")
    if "scores" in args.parts:
        lines.append(f"Scores: {state['scores_ok']} of {state['scores_expected']} rows ok")
    lines += [f"Program stopped: {message}" for message in state["stop_messages"]]
    lines.append(f"Errors: {len(state['errors'])}")
    lines += [error_text(row) for row in state["errors"][:20]]
    if len(state["errors"]) > 20:
        lines.append(f"  ... and {len(state['errors']) - 20} more, see the map log")
    lines += [
        f"Time of this start:         {duration_text(now_seconds - args.started)}",
        f"Computing time of all maps: {duration_text(computing)} (map log)",
        f"Results:                    {args.output_dir}",
        f"Messages of the program:    {args.run_log}",
    ]
    if not finished:
        lines += ["", f"The same command computes the missing parts: {args.command_text}"]
    return lines, finished


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["watch", "summary"])
    parser.add_argument("--recordings", required=True)
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--maps", nargs="+", default=[])
    parser.add_argument("--backgrounds", nargs="+", default=BACKGROUNDS)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-log", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--started", type=float, required=True)
    parser.add_argument("--refresh", type=float, default=10.0)
    parser.add_argument("--title", default="WASH")
    parser.add_argument("--description", default="")
    parser.add_argument("--command-text", default="")
    args = parser.parse_args(argv)
    if args.command == "watch":
        return run_watch(args)
    lines, finished = summary_lines(collect(args), args, time.time())
    show(lines)
    return 0 if finished else 1


if __name__ == "__main__":
    raise SystemExit(main())
