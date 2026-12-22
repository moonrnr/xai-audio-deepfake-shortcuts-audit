import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from main_study_runner.config import EXPECTED_AUDIO_MODIFIER_VERSION, STEPS
from main_study_runner.paths.dataset_paths import dataset_paths
from main_study_runner.processing.run_recording import run_recording
from main_study_runner.resume.read_ok_paths import read_ok_paths
from main_study_runner.runs.runs_for_dataset import runs_for_dataset


def run_dataset(
    recordings: pd.DataFrame, dataset: str, output_dir: str | Path, reports_dir: str | Path
) -> dict[str, Counter]:
    """Run every run of one dataset for its recordings, recording after recording, and print
    the progress after each recording and every error at once.

    The report and the log are read once at the start (which steps are done) and the sets are
    then updated as the steps run, so the same command continues an interrupted run.

    :param recordings: List of recordings (select_recordings); only rows of the dataset are
        used.
    :param dataset: Name of the dataset.
    :param output_dir: Folder of all audio files.
    :param reports_dir: Folder of the reports and logs.
    :returns: {"modify": Counter, "decode": Counter} of "done", "skipped", "error" and "crash".
    """
    paths = dataset_paths(reports_dir, dataset)
    ok_paths = {
        "modify": read_ok_paths(
            paths["report"], "program_version", EXPECTED_AUDIO_MODIFIER_VERSION
        ),
        "decode": read_ok_paths(
            paths["log"], "audio_modifier_version", EXPECTED_AUDIO_MODIFIER_VERSION, step="decode"
        ),
    }
    rows = recordings[recordings["dataset"] == dataset].to_dict("records")
    runs = runs_for_dataset(dataset)
    total = len(rows) * len(runs)
    counts = {step: Counter() for step in STEPS}

    for number, recording in enumerate(rows, start=1):
        for run in runs:
            result = run_recording(recording, run, output_dir, paths, ok_paths)
            for step in STEPS:
                if result[step] is None:
                    continue
                counts[step][result[step]] += 1
                if result[step] in ("error", "crash"):
                    print(
                        f"{dataset}: {result[step]} in {step} of {run} for "
                        f"{recording['file_id']} (see {paths['log']})",
                        file=sys.stderr,
                    )
        done_runs = number * len(runs)
        modify = counts["modify"]
        print(
            f"{dataset}: recording {number} / {len(rows)}, runs {done_runs} / {total} "
            f"(done {modify['done']}, skipped {modify['skipped']}, "
            f"errors {modify['error'] + modify['crash']})",
            flush=True,
        )
    return counts
