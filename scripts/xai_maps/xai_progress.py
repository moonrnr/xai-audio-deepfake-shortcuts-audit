"""Checks and progress of an XAI run, for the scripts next to it. Only reads files.

Started by run_xai_maps.sh (run 03), run_xai_maps_modified.sh (run 04, two tracks) and
run_xai_maps_unmodified_full.sh (run 05, two tracks, mode full) with the settings of the script
(repo folder as the current folder, PYTHONPATH=src):
  check    the checks before the start; exit code 1 if something is missing
  variant  the version of the recordings that the model (--model) reads
  count    "<maps there> <maps expected>" of the run, or of one model with --model
  todo     exit code 0 if the model (--model) still has maps to compute
  watch    draws the progress again every --refresh seconds, until it is stopped: of one model
           (--model, run 03) or of the tracks (--track and --track-log, run 04)
  summary  the summary at the end; exit code 1 if maps are missing
  test-summary  the summary of the short test of run 05: per model the maps, errors, seconds per
           map, the columns of every map against the length of the recording and the raw shape
           of Grad-CAM, and the largest GPU memory (--gpu-log); exit code 1 if something is wrong

The progress is only drawn on the screen, never written to a file. Only the standard library and
the settings of the explainer (main_study_explainer.config, no pandas, no torch), so it starts fast.
"""

import argparse
import csv
import math
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from main_study_explainer.config import DEFAULT_RAW_DIR, GRIDS, LOG_NAME, MODELS, SAMPLE_RATE_HZ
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


def model_variant(model, speech_variant, songs_variant):
    """Version of the recordings that the model reads: songs_variant for the SONICS models (their
    dataset is 05_sonics), speech_variant for the speech models."""
    return songs_variant if "05_sonics" in MODELS[model]["datasets"] else speech_variant


def missing_wav_text(missing, audio_dir):
    """One sentence about the missing WAV files, so it is clear what to copy.

    :param missing: (dataset, variant, path) of every missing file.
    :param audio_dir: Folder with the dataset folders.
    :returns: e.g. "Missing in /data: 04_in_the_wild/trim_both (the whole folder),
        05_sonics/lowpass_3000 (3 of 50 files)."
    """
    groups = {}
    for dataset, variant, path in missing:
        groups.setdefault((dataset, variant), []).append(path)
    parts = []
    for (dataset, variant), paths in sorted(groups.items()):
        folder = Path(audio_dir) / dataset / variant
        if not folder.is_dir():
            parts.append(f"{dataset}/{variant} (the whole folder)")
        else:
            files = "1 file" if len(paths) == 1 else f"{len(paths)} files"
            parts.append(f"{dataset}/{variant} ({files})")
    return f"Missing in {audio_dir}: " + ", ".join(parts) + "."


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


def log_means(rows):
    """Method -> mean seconds of the log rows "ok"."""
    seconds = {}
    for row in rows:
        if row["status"] == "ok" and row["seconds"]:
            seconds.setdefault(log_method(row), []).append(float(row["seconds"]))
    return {method: sum(values) / len(values) for method, values in seconds.items()}


def mean_seconds(rows, model, earlier_rows=()):
    """Mean seconds per map and method: from the log rows "ok" of this run; for a method without
    such rows from the log of an earlier run (earlier_rows, e.g. run 03 for run 04); otherwise
    the seconds of the earlier runs in DEFAULT_SECONDS."""
    means = dict(DEFAULT_SECONDS.get(model, {}))
    means.update(log_means(earlier_rows))
    means.update(log_means(rows))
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
        earlier = []
        if args.earlier_output_dir:
            earlier_dir = Path(args.earlier_output_dir) / MODELS[model]["folder"]
            earlier = read_log(earlier_dir / LOG_NAME.format(model=model))
        state.update(
            model=model,
            rows=rows,
            means=mean_seconds(rows, model, earlier),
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


def description_lines(description):
    """The line under the title that says what is computed (none for the unmodified run)."""
    return [description] if description else []


def render_progress(states, number, model_started, now_seconds, description=""):
    """Lines of the progress screen while model number `number` (1, 2, ...) is computed.

    :param states: collect() of all models, in the order of the run.
    :param number: Number of the model that runs now.
    :param model_started: Start of this model (seconds since 1970).
    :param now_seconds: Now (seconds since 1970).
    :param description: What is computed, e.g. "modified recordings (...)"; "" = no line.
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
        *description_lines(description),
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


def line_seconds(line):
    """Time of a line "=== 2026-12-26 10:00:00 CET  ..." of a track log, in seconds since 1970."""
    moment = datetime.strptime(line[4:23], "%Y-%m-%d %H:%M:%S")
    try:
        from zoneinfo import ZoneInfo

        return moment.replace(tzinfo=ZoneInfo("Europe/Warsaw")).timestamp()
    except Exception:
        return moment.replace(tzinfo=timezone(timedelta(hours=1))).timestamp()


def read_track(log_path):
    """Where a track is, from the "===" lines of its log since the last line "track N started"
    (written first by every start of the track, so older starts are left out).

    :param log_path: Log file of the track (e.g. 04_xai_maps_track_1.log).
    :returns: {"model": model running now or None, "model_started": its start (seconds) or None,
        "ended": models that ended in this start, "finished": True after "track N finished"}.
    """
    info = {"model": None, "model_started": None, "ended": [], "finished": False}
    path = Path(log_path)
    if not path.is_file():
        return info
    with open(path, encoding="utf-8", errors="replace") as file:
        lines = [line.strip() for line in file if line.startswith("=== ")]
    for line in lines:
        text = line[line.index("  ") + 2 :] if "  " in line else ""
        if text.startswith("track ") and text.endswith(" started"):
            info = {"model": None, "model_started": None, "ended": [], "finished": False}
        elif text.startswith("track ") and text.endswith(" finished"):
            info["finished"] = True
        elif ": " in text and ", " in text:
            model, what = text.split(": ", 1)[1].split(", ", 1)
            if what == "start":
                info["model"], info["model_started"] = model, line_seconds(line)
            else:
                info["ended"].append(model)
                info["model"], info["model_started"] = None, None
    return info


def track_seconds(track_states, position, loading):
    """Seconds left in one track: the maps still missing of the model that runs now (at
    position) and of the later models, x their seconds per map, plus LOAD_SECONDS for every
    model that still has to be loaded. Models before position are not computed again in this
    start (they ended, maybe with errors).

    :param track_states: collect() states of the models of the track, in the order of the track.
    :param position: Index of the model that runs now; len(track_states) = the track is finished.
    :param loading: True if the model at position has no map of this start yet.
    """
    seconds = 0.0
    for index, state in enumerate(track_states):
        if index < position or is_complete(state):
            continue
        remaining = {m: state["expected"][m] - state["done"][m] for m in state["expected"]}
        loads = 1 if index > position or loading else 0
        seconds += estimate_seconds(remaining, state["means"], loads)
    return seconds


def track_position(track, states_by_model, info):
    """Index of the model of the track that runs now (or comes next); len(track) = finished."""
    if info["finished"]:
        return len(track)
    if info["model"] in track:
        return track.index(info["model"])
    ended = [track.index(model) for model in info["ended"] if model in track]
    start = max(ended) + 1 if ended else 0
    for index in range(start, len(track)):
        if not is_complete(states_by_model[track[index]]):
            return index
    return len(track)


def render_tracks(states, tracks, infos, now_seconds, description="", estimate_text="estimate"):
    """Lines of the progress screen of a run with tracks (models computed at the same time).

    The time left is the time of the longest track (the tracks run at the same time).

    :param states: collect() of all models, in the order of the table.
    :param tracks: Models of every track, e.g. [["wav2vec_la", ...], ["wav2vec_df", ...]].
    :param infos: read_track() of every track.
    :param now_seconds: Now (seconds since 1970).
    :param description: What is computed (line under the title).
    :param estimate_text: Word(s) before ", the longer track", e.g. "rough estimate" (run 05).
    """
    now = polish_time(datetime.fromtimestamp(now_seconds, timezone.utc))
    by_model = {state["model"]: state for state in states}
    status = {state["model"]: "done" if is_complete(state) else "incomplete" for state in states}
    now_lines, longest = [], 0.0
    for number, (track, info) in enumerate(zip(tracks, infos, strict=True), start=1):
        position = track_position(track, by_model, info)
        label = f"Track {number}:"
        if position == len(track):
            now_lines.append(f"{label:<11}finished")
            continue
        current = by_model[track[position]]
        model_started = info["model_started"] or now_seconds
        loading = not current["log_changed"] or current["log_changed"] < model_started
        status[current["model"]] = "loading" if loading else "running"
        for model in track[position + 1 :]:
            if not is_complete(by_model[model]):
                status[model] = "waiting"
        recording = min(current["complete"] + 1, current["total"])
        now_lines.append(
            f"{label:<11}{current['model']}, recording {recording} of {current['total']}"
        )
        seconds = track_seconds([by_model[m] for m in track], position, loading)
        longest = max(longest, seconds)
    end = polish_time(datetime.fromtimestamp(now_seconds + longest, timezone.utc))
    done, expected = totals(states)
    share = 100 * done / expected if expected else 100
    changes = [state["log_changed"] for state in states if state["log_changed"]]
    last = f"{duration_text(now_seconds - max(changes))} ago" if changes else "no map yet"
    lines = [
        f"XAI MAPS, {now:%H:%M:%S}",
        *description_lines(description),
        "",
        f"{bar_text(done, expected)} {done} of {expected} maps ({int(share)}%)",
        *now_lines,
        f"Time left: about {duration_text(longest)}, end about {clock_text(end, now)} "
        f"({estimate_text}, the longer track)",
        f"Last map:  {last}",
        "",
    ]
    lines += table_lines(states, statuses=[status[state["model"]] for state in states])
    errors = [row for state in states for row in state["errors"]]
    lines += ["", f"Errors: {len(errors)}"]
    lines += [error_text(row) for row in errors[-5:]]
    lines += ["", STOP_LINE]
    return lines


def table_lines(states, number=None, loading=False, statuses=None):
    """Table of the models: recordings with all maps, maps per method, status (statuses: the
    status of every model, for the tracks; otherwise from number and loading)."""
    methods = list(states[0]["expected"])
    header = f"   {'model':<12} {'recordings':>11}" + "".join(
        f"{METHOD_TEXT.get(m, m):>18}" for m in methods
    )
    lines = [header + "   status"]
    for index, state in enumerate(states, start=1):
        if statuses is not None:
            status = statuses[index - 1]
        elif is_complete(state):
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


def wav_frames(path):
    """Number of samples of a mono WAV file, read from its header (standard library only; the
    wave module does not read float WAV files)."""
    with open(path, "rb") as file:
        if file.read(12)[8:12] != b"WAVE":
            raise ValueError(f"{path} is not a WAV file")
        block_align = None
        while True:
            header = file.read(8)
            if len(header) < 8:
                raise ValueError(f"{path} has no data chunk")
            name, size = header[:4], int.from_bytes(header[4:], "little")
            if name == b"fmt ":
                fmt = file.read(size)
                block_align = int.from_bytes(fmt[12:14], "little")
            elif name == b"data":
                return size // block_align
            else:
                file.seek(size + size % 2, 1)


def gpu_peak(path):
    """Largest number in the GPU log (one value of nvidia-smi memory.used in MiB per line), or
    None if the file is missing or has no number."""
    path = Path(path)
    if not path.is_file():
        return None
    values = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            continue
    return max(values) if values else None


def map_columns(path):
    """Number of time columns of a map file (header "hz,<start of column 1>,..."), or None."""
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as file:
        return len(file.readline().strip().split(",")) - 1


def test_summary_lines(states, recordings, args, gpu_mib):
    """Lines of the summary of the short test, and the number of problems.

    For every model: maps there, errors, mean seconds per map and method (log rows "ok" of the
    test recordings), and for every recording the columns of every map against the columns that
    its length needs (cell 0.1 s, the last one can be shorter), with the raw shape of Grad-CAM.

    :param states: collect() of the models (with the list of the test).
    :param recordings: Rows of the list of the test.
    :param args: Arguments (audio_dir, output_dir, grid, mode, speech_variant).
    :param gpu_mib: gpu_peak() of the GPU log, or None.
    :returns: (lines, number of problems: errors, missing maps and wrong numbers of columns).
    """
    lines, problems = [], 0
    cell_s = GRIDS[args.grid]["cell_s"]
    for state in states:
        model = state["model"]
        done, expected = totals([state])
        problems += len(state["errors"]) + (expected - done)
        lines += ["", f"{model}: {done} of {expected} maps, errors: {len(state['errors'])}"]
        lines += [error_text(row) for row in state["errors"]]
        wanted = {row["file_id"] for row in recordings}
        means = log_means([row for row in state["rows"] if row["file_id"] in wanted])
        seconds = ", ".join(
            f"{METHOD_TEXT.get(method, method)} {means[method]:.1f}"
            for method in state["expected"]
            if method in means
        )
        lines.append(f"  seconds per map: {seconds or 'no map yet'}")
        model_dir = Path(args.output_dir) / MODELS[model]["folder"]
        folders = map_folders(model, args.methods, args.ig_steps, args.grid, args.mode)
        for row in recordings:
            if row["dataset"] not in MODELS[model]["datasets"]:
                continue
            file_id = row["file_id"]
            audio = audio_file_path(args.audio_dir, row["dataset"], file_id, args.speech_variant)
            samples = wav_frames(audio)
            needed = math.ceil(samples / (cell_s * SAMPLE_RATE_HZ))
            found = {
                name: map_columns(model_dir / name / f"{file_id}.csv")
                for names in folders.values()
                for name in names
            }
            wrong = {name: n for name, n in found.items() if n is not None and n != needed}
            values = sorted({n for n in found.values() if n is not None})
            status = "PROBLEM" if wrong else "OK"
            problems += len(wrong)
            shapes = [
                r["raw_shape"]
                for r in state["rows"]
                if r["file_id"] == file_id and r["method"] == "grad_cam" and r["status"] == "ok"
            ]
            text = ", ".join(map(str, values)) if values else "no map"
            lines.append(
                f"  {file_id:<6} {samples / SAMPLE_RATE_HZ:6.2f} s: columns {text} "
                f"(needed {needed}) {status}; Grad-CAM raw {shapes[-1] if shapes else '-'}"
            )
            lines += [f"      {name}: {n} columns PROBLEM" for name, n in wrong.items()]
    gpu = "not available (no nvidia-smi)" if gpu_mib is None else f"{gpu_mib:.0f} MiB"
    lines += ["", f"Largest GPU memory used (both tracks together): {gpu}"]
    return lines, problems


def run_test_summary(args, states):
    """The summary of the short test (run 05)."""
    now = polish_time(datetime.now(timezone.utc))
    recordings = read_recordings(args.recordings)
    lines, problems = test_summary_lines(states, recordings, args, gpu_peak(args.gpu_log))
    done, expected = totals(states)
    head = [
        f"XAI MAPS, {now:%H:%M:%S}",
        *description_lines(args.description),
        "",
        f"Short test: {done} of {expected} maps, problems: {problems}",
    ]
    if problems:
        tail = [
            "",
            f"Look at the problems first. The same command tries again: {args.command_text}",
        ]
    else:
        tail = ["", f"Everything OK. The long run: {args.long_command_text}"]
    show(head + lines + tail)
    return 1 if problems else 0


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

    used = {}  # (dataset, file_id) -> variant that its models read
    for model in args.models:
        variant = model_variant(model, args.speech_variant, args.songs_variant)
        for row in recordings:
            if row["dataset"] in MODELS[model]["datasets"]:
                used[(row["dataset"], row["file_id"])] = variant
    missing = []
    for (dataset, file_id), variant in sorted(used.items()):
        path = audio_file_path(args.audio_dir, dataset, file_id, variant)
        if not path.is_file():
            missing.append((dataset, variant, path))
    value = f"{len(used) - len(missing)} of {len(used)}"
    if missing:
        print(ROW.format("WAV files", value, "PROBLEM"))
        if {variant for _, variant, _ in missing} == {"identity"}:  # as in run 03
            files = "1 WAV file is" if len(missing) == 1 else f"{len(missing)} WAV files are"
            example = min(path for _, _, path in missing).relative_to(args.audio_dir)
            print(f"{files} missing in the audio folder {args.audio_dir}, e.g. {example}.")
        else:
            print(missing_wav_text(missing, args.audio_dir))
        return 1
    print(ROW.format("WAV files", value, "OK"))

    if args.raw_dir is not None and Path(args.raw_dir) != Path(DEFAULT_RAW_DIR):  # run 03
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
        *description_lines(args.description),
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
        lines += ["", f"The same command tries the missing maps again: {args.command_text}"]
    show(lines)
    return 0 if done == expected else 1


def run_watch(args):
    """Draws the progress again every args.refresh seconds until it gets SIGTERM, or until the
    script that started it is gone (then its parent process changes)."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    number = args.models.index(args.model) + 1 if args.model else None
    parent = os.getppid()
    while os.getppid() == parent:
        states = collect(args)
        if args.track:
            infos = [read_track(log) for log in args.track_log]
            lines = render_tracks(
                states, args.track, infos, time.time(), args.description, args.estimate_text
            )
        else:
            lines = render_progress(
                states, number, args.model_started, time.time(), args.description
            )
        show(lines)
        end = time.time() + args.refresh
        while time.time() < end and os.getppid() == parent:
            time.sleep(min(1.0, args.refresh))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=["check", "variant", "count", "todo", "watch", "summary", "test-summary"],
    )
    parser.add_argument("--recordings", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--raw-dir")  # run 03: the check that it is the folder of the explainer
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--ig-steps", type=int, required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--needed-gb", type=float, required=True)
    parser.add_argument("--refresh", type=float, required=True)
    parser.add_argument("--started", type=float, required=True)
    parser.add_argument("--speech-variant", default="identity")
    parser.add_argument("--songs-variant", default="identity")
    parser.add_argument("--description", default="")
    parser.add_argument("--command-text", default="bash scripts/xai_maps/run_xai_maps.sh")
    parser.add_argument("--earlier-output-dir")  # seconds per map until this run has its own
    parser.add_argument("--track", nargs="+", action="append", default=[])  # models of a track
    parser.add_argument("--track-log", action="append", default=[])  # log file of every track
    parser.add_argument("--model")
    parser.add_argument("--model-started", type=float)
    parser.add_argument("--estimate-text", default="estimate")  # run 05: "rough estimate"
    parser.add_argument("--gpu-log")  # test-summary: nvidia-smi memory.used, one value per line
    parser.add_argument("--long-command-text", default="")  # test-summary: the long run
    args = parser.parse_args(argv)

    if args.command == "check":
        return run_check(args)
    if args.command == "variant":
        print(model_variant(args.model, args.speech_variant, args.songs_variant))
        return 0
    if args.command == "watch":
        return run_watch(args)
    states = collect(args)
    if args.command == "summary":
        return run_summary(args, states)
    if args.command == "test-summary":
        return run_test_summary(args, states)
    chosen = [state for state in states if args.model in (None, state["model"])]
    done, expected = totals(chosen)
    if args.command == "count":
        print(done, expected)
        return 0
    return 0 if done < expected else 1  # todo


if __name__ == "__main__":
    raise SystemExit(main())
