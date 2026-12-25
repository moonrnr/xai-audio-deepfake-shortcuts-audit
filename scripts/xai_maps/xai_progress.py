"""Checks and progress of the main XAI run, for run_xai_maps.sh next to it. Only reads files.

Started by run_xai_maps.sh with its settings (repo folder as the current folder, PYTHONPATH=src):
  check    the checks before the start; exit code 1 if something is missing
  count    "<maps there> <maps expected>" of the run, or of one model with --model
  todo     exit code 0 if the model (--model) still has maps to compute
  watch    draws the progress again every --refresh seconds, until it is stopped
  summary  the summary at the end; exit code 1 if maps are missing

The progress is only drawn on the screen, never written to a file. Only the standard library and
the settings of the explainer (main_study_explainer.config, no pandas, no torch), so it starts fast.
"""

import argparse
import csv
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from main_study_explainer.config import DEFAULT_RAW_DIR, LOG_NAME, MODELS
from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_explainer.processing.map_jobs import map_jobs

# seconds per map from the earlier runs (run 02, RTX 4090; IG with 200 steps), used for a model
# until this run has its own seconds in the explainer log
DEFAULT_SECONDS = {
    "aasist": {"feature_ablation": 4.0, "ig": 4.5, "grad_cam": 0.2},
    "rawnet2": {"feature_ablation": 2.8, "ig": 4.2, "grad_cam": 0.2},
    "wav2vec_la": {"feature_ablation": 12.4, "ig": 10.0, "grad_cam": 0.2},
    "wav2vec_df": {"feature_ablation": 12.4, "ig": 10.1, "grad_cam": 0.2},
    "sonics_5s": {"feature_ablation": 4.1, "ig": 4.3, "grad_cam": 0.2},
    "sonics_120s": {"feature_ablation": 17.3, "ig": 7.0, "grad_cam": 0.2},
}
# start of the program and loading of one model
LOAD_SECONDS = 6 * 60
METHOD_TEXT = {
    "feature_ablation": "feature_ablation",
    "ig": "IG",
    "grad_cam": "Grad-CAM",
    "occlusion": "occlusion",
}
BAR_WIDTH = 40
ROW = "  {:<22} {:<25} {}"
STOP_LINE = "Ctrl+C stops the run. To leave it running, detach from tmux: Ctrl+B, then D."


def read_recordings(path):
    """Rows of the list of recordings (CSV of notebook 15a) as dicts."""
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def model_file_ids(recordings, model):
    """file_id of the recordings of the model (its datasets), in the order of the list."""
    datasets = set(MODELS[model]["datasets"])
    return [row["file_id"] for row in recordings if row["dataset"] in datasets]


def map_folders(model, methods, ig_steps, grid, mode):
    """Method -> names of its map folders, e.g. {"ig": ["ig_200_zeros_main_original", ...]}."""
    folders = {}
    for method, name, background in map_jobs(methods, ["zeros", "noise"], model, ig_steps):
        parts = [name] + ([background] if background else []) + [grid, mode]
        folders.setdefault(method, []).append("_".join(parts))
    return folders


def model_state(model_dir, file_ids, folders):
    """Maps that are there, per method, and the recordings with all their maps.

    :param model_dir: Folder of the model in the output folder (e.g. .../01_aasist).
    :param file_ids: Recordings of the model.
    :param folders: Method -> map folders (map_folders).
    :returns: {"total", "complete" (number of recordings with all maps), "complete_ids",
        "done": {method: n}, "expected": {method: n}}.
    """
    wanted = set(file_ids)
    complete = set(file_ids)
    done, expected = {}, {}
    for method, names in folders.items():
        done[method] = 0
        expected[method] = len(names) * len(wanted)
        for name in names:
            have = {path.stem for path in (Path(model_dir) / name).glob("*.csv")} & wanted
            done[method] += len(have)
            complete &= have
    return {
        "total": len(wanted),
        "complete": len(complete),
        "complete_ids": complete,
        "done": done,
        "expected": expected,
    }


def read_log(path):
    """Rows of an explainer log (one row per map), [] if there is none yet."""
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def log_method(row):
    """Method of a log row as in --method: "ig_200" -> "ig"."""
    return "ig" if row["method"].startswith("ig") else row["method"]


def mean_seconds(rows, model):
    """Mean seconds per map and method: from the log rows "ok" of this run, otherwise the
    seconds of the earlier runs (DEFAULT_SECONDS)."""
    means = dict(DEFAULT_SECONDS.get(model, {}))
    seconds = {}
    for row in rows:
        if row["status"] == "ok" and row["seconds"]:
            seconds.setdefault(log_method(row), []).append(float(row["seconds"]))
    for method, values in seconds.items():
        means[method] = sum(values) / len(values)
    return means


def estimate_seconds(remaining, means, loads):
    """Seconds left: maps still to do x mean seconds per map, plus LOAD_SECONDS per model that
    still has to be loaded.

    :param remaining: Method -> maps still to do.
    :param means: Method -> seconds per map (a method without a value counts 0).
    :param loads: Number of models that still have to be loaded.
    """
    return sum(n * means.get(method, 0.0) for method, n in remaining.items()) + loads * LOAD_SECONDS


def open_errors(rows, model_dir, complete_ids):
    """Log rows with an error whose map is still missing (a map written later is not an error).
    A row "setup" (the recording could not be read) counts while the recording has maps missing."""
    errors = []
    for row in rows:
        if row["status"] == "ok":
            continue
        if row["map"]:
            name = "_".join(
                p for p in (row["map"], row["background"], row["grid"], row["mode"]) if p
            )
            if (Path(model_dir) / name / f"{row['file_id']}.csv").is_file():
                continue
        elif row["file_id"] in complete_ids:
            continue
        errors.append(row)
    return errors


def duration_text(seconds):
    """'7 h 10 min', '12 min', '0 min'."""
    minutes = int(round(max(seconds, 0) / 60))
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def bar_text(done, total):
    """[####......] with BAR_WIDTH marks."""
    filled = int(BAR_WIDTH * done / total) if total else BAR_WIDTH
    return "[" + "#" * filled + "." * (BAR_WIDTH - filled) + "]"


def polish_time(moment):
    """The moment in Polish time (Europe/Warsaw; CET if the time zone data is missing)."""
    try:
        from zoneinfo import ZoneInfo

        return moment.astimezone(ZoneInfo("Europe/Warsaw"))
    except Exception:
        return moment.astimezone(timezone(timedelta(hours=1)))


def clock_text(moment, now):
    """'23:10', or '26.12. 07:10' if it is not today."""
    if moment.date() == now.date():
        return f"{moment:%H:%M}"
    return f"{moment:%d.%m.} {moment:%H:%M}"


def collect(args):
    """State of every model of the run: maps, recordings, log rows, errors, newest log change."""
    recordings = read_recordings(args.recordings)
    states = []
    for model in args.models:
        model_dir = Path(args.output_dir) / MODELS[model]["folder"]
        file_ids = model_file_ids(recordings, model)
        folders = map_folders(model, args.methods, args.ig_steps, args.grid, args.mode)
        state = model_state(model_dir, file_ids, folders)
        log_path = model_dir / LOG_NAME.format(model=model)
        rows = read_log(log_path)
        state.update(
            model=model,
            rows=rows,
            means=mean_seconds(rows, model),
            errors=open_errors(rows, model_dir, state["complete_ids"]),
            log_changed=log_path.stat().st_mtime if log_path.is_file() else None,
        )
        states.append(state)
    return states


def totals(states):
    """(maps there, maps expected) over the given model states."""
    done = sum(sum(state["done"].values()) for state in states)
    expected = sum(sum(state["expected"].values()) for state in states)
    return done, expected


def is_complete(state):
    return state["done"] == state["expected"]


def render_progress(states, number, model_started, now_seconds):
    """Lines of the progress screen while model number `number` (1, 2, ...) is computed.

    :param states: collect() of all models, in the order of the run.
    :param number: Number of the model that runs now.
    :param model_started: Start of this model (seconds since 1970).
    :param now_seconds: Now (seconds since 1970).
    """
    now = polish_time(datetime.fromtimestamp(now_seconds, timezone.utc))
    done, expected = totals(states)
    share = 100 * done / expected if expected else 100
    current = states[number - 1]
    loading = not current["log_changed"] or current["log_changed"] < model_started
    seconds = 0.0
    loads = 1 if loading else 0
    for index, state in enumerate(states, start=1):
        if index < number or is_complete(state):
            continue
        remaining = {m: state["expected"][m] - state["done"][m] for m in state["expected"]}
        seconds += estimate_seconds(remaining, state["means"], 0)
        loads += index > number
    seconds += loads * LOAD_SECONDS
    end = polish_time(datetime.fromtimestamp(now_seconds + seconds, timezone.utc))
    recording = min(current["complete"] + 1, current["total"])
    changes = [state["log_changed"] for state in states if state["log_changed"]]
    last = f"{duration_text(now_seconds - max(changes))} ago" if changes else "no map yet"

    lines = [
        f"XAI MAPS, {now:%H:%M:%S}",
        "",
        f"{bar_text(done, expected)} {done} of {expected} maps ({int(share)}%)",
        f"Now:       model {number} of {len(states)}: {current['model']}, "
        f"recording {recording} of {current['total']}",
        f"Time left: about {duration_text(seconds)}, end about {clock_text(end, now)} (estimate)",
        f"Last map:  {last}",
        "",
    ]
    lines += table_lines(states, number, loading)
    errors = [row for state in states for row in state["errors"]]
    lines += ["", f"Errors: {len(errors)}"]
    lines += [error_text(row) for row in errors[-5:]]
    lines += ["", STOP_LINE]
    return lines


def table_lines(states, number=None, loading=False):
    """Table of the models: recordings with all maps, maps per method, status."""
    methods = list(states[0]["expected"])
    header = f"   {'model':<12} {'recordings':>11}" + "".join(
        f"{METHOD_TEXT.get(m, m):>18}" for m in methods
    )
    lines = [header + "   status"]
    for index, state in enumerate(states, start=1):
        if is_complete(state):
            status = "done"
        elif index == number:
            status = "loading" if loading else "running"
        elif number is not None and index > number:
            status = "waiting"
        else:
            status = "incomplete"
        counts = [f"{state['done'][m]}/{state['expected'][m]}" for m in methods]
        cells = "".join(f"{count:>18}" for count in counts)
        recordings = f"{state['complete']}/{state['total']}"
        lines.append(f"{index}. {state['model']:<12} {recordings:>11}{cells}   {status}")
    return lines


def error_text(row):
    what = " ".join(p for p in (row["map"] or row["method"], row["background"]) if p)
    return f"  {row['model']} {row['file_id']} {what}: {row['error']}"


def show(lines):
    """Draws the lines; on a terminal first clears it, so the screen is drawn in the same place."""
    if sys.stdout.isatty():
        print("\033[H\033[2J", end="")
    print("\n".join(lines), flush=True)


def run_check(args):
    """The checks of the start (after the explainer version, which the shell script checks)."""
    path = Path(args.recordings)
    if not path.is_file():
        print(ROW.format("recordings", "list missing", "PROBLEM"))
        print(f"The list of recordings {path} does not exist.")
        return 1
    recordings = read_recordings(path)
    speech = [m for m in args.models if "05_sonics" not in MODELS[m]["datasets"]]
    songs = [m for m in args.models if m not in speech]
    n_speech = len(model_file_ids(recordings, speech[0])) if speech else 0
    n_songs = len(model_file_ids(recordings, songs[0])) if songs else 0
    empty = [m for m in args.models if not model_file_ids(recordings, m)]
    value = f"{n_speech} speech, {n_songs} songs"
    if empty:
        print(ROW.format("recordings", value, "PROBLEM"))
        print(f"The list has no recordings for {', '.join(empty)}.")
        return 1
    print(ROW.format("recordings", value, "OK"))

    used = {
        (row["dataset"], row["file_id"])
        for row in recordings
        if any(row["dataset"] in MODELS[m]["datasets"] for m in args.models)
    }
    missing = sorted(
        audio_file_path(args.audio_dir, dataset, file_id)
        for dataset, file_id in used
        if not audio_file_path(args.audio_dir, dataset, file_id).is_file()
    )
    value = f"{len(used) - len(missing)} of {len(used)}"
    if missing:
        print(ROW.format("WAV files", value, "PROBLEM"))
        files = "1 WAV file is" if len(missing) == 1 else f"{len(missing)} WAV files are"
        example = missing[0].relative_to(args.audio_dir)
        print(f"{files} missing in the audio folder {args.audio_dir}, e.g. {example}.")
        return 1
    print(ROW.format("WAV files", value, "OK"))

    if Path(args.raw_dir) != Path(DEFAULT_RAW_DIR):
        print(ROW.format("raw folder", str(args.raw_dir), "PROBLEM"))
        print(f"The explainer writes the raw results to {DEFAULT_RAW_DIR}, not to {args.raw_dir}.")
        return 1

    free_gb = shutil.disk_usage(".").free / 1e9
    value = f"{free_gb:.0f} GB (needed {args.needed_gb:g} GB)"
    if free_gb < args.needed_gb:
        print(ROW.format("free disk space", value, "PROBLEM"))
        print(
            f"The disk has only {free_gb:.1f} GB free, the run needs about {args.needed_gb:g} GB."
        )
        return 1
    print(ROW.format("free disk space", value, "OK"))
    return 0


def run_summary(args, states):
    """The summary of the end (also when everything was already computed)."""
    now = polish_time(datetime.now(timezone.utc))
    done, expected = totals(states)
    errors = [row for state in states for row in state["errors"]]
    computing = sum(
        float(row["seconds"]) for state in states for row in state["rows"] if row["seconds"]
    )
    word = "Finished" if done == expected else "Not finished"
    lines = [
        f"XAI MAPS, {now:%H:%M:%S}",
        "",
        f"{word}: {done} of {expected} maps",
        f"Errors: {len(errors)}",
    ]
    lines += [error_text(row) for row in errors[:20]]
    if len(errors) > 20:
        lines.append(f"  ... and {len(errors) - 20} more, see the explainer logs")
    lines += [
        f"Time of this start:         {duration_text(time.time() - args.started)}",
        f"Computing time of all maps: {duration_text(computing)} (explainer logs)",
        f"Maps:                       {args.output_dir}",
    ]
    if done != expected:
        lines += [
            "",
            "The same command tries the missing maps again: bash scripts/xai_maps/run_xai_maps.sh",
        ]
    show(lines)
    return 0 if done == expected else 1


def run_watch(args):
    """Draws the progress again every args.refresh seconds until it gets SIGTERM, or until the
    script that started it is gone (then its parent process changes)."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    number = args.models.index(args.model) + 1
    parent = os.getppid()
    while os.getppid() == parent:
        show(render_progress(collect(args), number, args.model_started, time.time()))
        end = time.time() + args.refresh
        while time.time() < end and os.getppid() == parent:
            time.sleep(min(1.0, args.refresh))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["check", "count", "todo", "watch", "summary"])
    parser.add_argument("--recordings", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--ig-steps", type=int, required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--needed-gb", type=float, required=True)
    parser.add_argument("--refresh", type=float, required=True)
    parser.add_argument("--started", type=float, required=True)
    parser.add_argument("--model")
    parser.add_argument("--model-started", type=float)
    args = parser.parse_args(argv)

    if args.command == "check":
        return run_check(args)
    if args.command == "watch":
        return run_watch(args)
    states = collect(args)
    if args.command == "summary":
        return run_summary(args, states)
    chosen = [state for state in states if args.model in (None, state["model"])]
    done, expected = totals(chosen)
    if args.command == "count":
        print(done, expected)
        return 0
    return 0 if done < expected else 1  # todo


if __name__ == "__main__":
    raise SystemExit(main())
