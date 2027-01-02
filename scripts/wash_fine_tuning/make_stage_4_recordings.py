"""The recordings of Stage 4 of docs/wash_fine_tuning_plan.md (step 8), on the Mac, without a model.

Writes the runs identity (with silence) and, if asked, trim_both (without silence) of every
recording of one list of notebook 19a, with the code and the settings of the main study: every
file is made by main_study_runner.processing.run_recording (audio-modifier 1.0.0, the settings of
main_study_runner.config.RUNS, trim -30 dB, keep 0 s). main_study_runner itself always runs all
11 runs of the main study, so this script only chooses the runs and the folders.

Output: <output-dir>/<dataset>/<run>/<file_id>.wav, and one report of audio-modifier and one
runner log per dataset in --reports-dir (the format of the main study). A file that exists and
has an "ok" row is skipped, so the same command continues an interrupted run. The folder of the
main study (outputs/main_study/) is refused.

The commands are in notebook 19e_wash_stage_4_recordings. Run from the project folder:
  uv run python scripts/wash_fine_tuning/make_stage_4_recordings.py \\
      --recordings results/wash_fine_tuning/19a_wash_lists_output/dev_2000.csv \\
      --runs identity trim_both --output-dir outputs/wash_fine_tuning/modified_files \\
      --reports-dir results/wash_fine_tuning/19e_wash_stage_4_recordings_output/reports/dev_2000
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

import audio_modifier
from audio_modifier.config import REPORT_COLUMNS
from audio_modifier.report.check_report_header import check_report_header
from main_study_runner import __version__ as runner_version
from main_study_runner.config import (
    DEFAULT_OUTPUT_DIR,
    EXPECTED_AUDIO_MODIFIER_VERSION,
    LOG_COLUMNS,
    STEPS,
)
from main_study_runner.log.format_summary import format_summary
from main_study_runner.paths.dataset_paths import dataset_paths
from main_study_runner.processing.run_recording import run_recording
from main_study_runner.recordings.select_recordings import select_recordings
from main_study_runner.resume.read_ok_paths import read_ok_paths
from xai_audio_deepfake_shortcuts_audit.utils.find_repo_root import find_repo_root

PROGRAM = "make_stage_4_recordings"
# the only runs of the main study that Stage 4 needs
RUNS = ["identity", "trim_both"]
# columns of the list of recordings that are read
COLUMNS = ["dataset", "file_id", "label", "path"]


def parse_arguments(argv):
    """Command line options; argparse exits with 2 on wrong arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recordings", required=True, metavar="PATH.csv", help="list of 19a")
    parser.add_argument("--runs", required=True, nargs="+", choices=RUNS)
    parser.add_argument("--output-dir", required=True, metavar="DIR", help="audio files")
    parser.add_argument("--reports-dir", required=True, metavar="DIR", help="reports and logs")
    parser.add_argument("--limit", type=int, metavar="N", help="trial: first N per label")
    args = parser.parse_args(argv)
    args.runs = [run for run in RUNS if run in args.runs]
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if is_inside(args.output_dir, DEFAULT_OUTPUT_DIR.parent) or is_inside(
        args.reports_dir, DEFAULT_OUTPUT_DIR.parent
    ):
        parser.error(f"never write into the folder of the main study ({DEFAULT_OUTPUT_DIR.parent})")
    return args


def is_inside(path, folder):
    """True if path is the folder or a folder or file inside it (both relative to the current
    folder or absolute)."""
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


def read_list(path, limit):
    """The recordings of the list (file_id as text), with a limit the first N per dataset and
    label; resample_via_hz is set to None (used only by the run resample)."""
    recordings = pd.read_csv(path, dtype={"file_id": str})
    missing = [column for column in COLUMNS if column not in recordings.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if recordings.duplicated(["dataset", "file_id"]).any():
        raise ValueError(f"{path}: a recording (dataset, file_id) appears twice")
    datasets = list(dict.fromkeys(recordings["dataset"]))
    return select_recordings(recordings[COLUMNS], datasets, limit).assign(resample_via_hz=None)


def main(argv=None):
    args = parse_arguments(argv)
    try:
        cwd = Path.cwd()
        if find_repo_root(cwd) != cwd:
            raise ValueError(f"run it from the project folder, not from {cwd}")
        if audio_modifier.__version__ != EXPECTED_AUDIO_MODIFIER_VERSION:
            raise ValueError(
                f"audio-modifier {audio_modifier.__version__} is installed, the main study "
                f"used {EXPECTED_AUDIO_MODIFIER_VERSION}"
            )
        recordings = read_list(args.recordings, args.limit)
        missing = [path for path in recordings["path"] if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} input files not found, e.g. {missing[0]}")
        datasets = list(dict.fromkeys(recordings["dataset"]))
        for dataset in datasets:
            paths = dataset_paths(args.reports_dir, dataset)
            check_report_header(paths["report"], REPORT_COLUMNS)
            check_report_header(paths["log"], LOG_COLUMNS)
    except (OSError, ValueError) as error:
        print(f"{PROGRAM}: error: {error}", file=sys.stderr)
        return 1

    # the terminal output is the one of main_study_runner (cli.main and run_dataset), only with
    # the runs of this command
    print(
        f"{PROGRAM} (main-study-runner {runner_version}), audio-modifier "
        f"{audio_modifier.__version__}: {len(recordings)} recordings of {len(datasets)} "
        f"dataset(s), audio files in {args.output_dir}, reports in {args.reports_dir}",
        flush=True,
    )
    start = time.perf_counter()
    counts = {}
    for dataset in datasets:
        paths = dataset_paths(args.reports_dir, dataset)
        ok_paths = {
            "modify": read_ok_paths(
                paths["report"], "program_version", EXPECTED_AUDIO_MODIFIER_VERSION
            ),
            "decode": read_ok_paths(
                paths["log"],
                "audio_modifier_version",
                EXPECTED_AUDIO_MODIFIER_VERSION,
                step="decode",
            ),
        }
        rows = recordings[recordings["dataset"] == dataset].to_dict("records")
        total = len(rows) * len(args.runs)
        counts[dataset] = {step: Counter() for step in STEPS}
        for number, recording in enumerate(rows, start=1):
            for run in args.runs:
                result = run_recording(recording, run, args.output_dir, paths, ok_paths)
                for step in STEPS:
                    if result[step] is None:
                        continue
                    counts[dataset][step][result[step]] += 1
                    if result[step] in ("error", "crash"):
                        print(
                            f"{dataset}: {result[step]} in {step} of {run} for "
                            f"{recording['file_id']} (see {paths['log']})",
                            file=sys.stderr,
                        )
            modify = counts[dataset]["modify"]
            print(
                f"{dataset}: recording {number} / {len(rows)}, runs {number * len(args.runs)} / "
                f"{total} (done {modify['done']}, skipped {modify['skipped']}, "
                f"errors {modify['error'] + modify['crash']})",
                flush=True,
            )
    print(format_summary(counts, time.perf_counter() - start))

    failed = sum(
        steps[step][result]
        for steps in counts.values()
        for step in steps
        for result in ("error", "crash")
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
