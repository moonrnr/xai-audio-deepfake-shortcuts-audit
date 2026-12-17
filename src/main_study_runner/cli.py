import argparse
import sys
import time
from pathlib import Path

import audio_modifier
from audio_modifier.config import REPORT_COLUMNS
from audio_modifier.report.check_report_header import check_report_header
from main_study_runner import __version__
from main_study_runner.config import (
    DATASETS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_REPORTS_DIR,
    EXPECTED_AUDIO_MODIFIER_VERSION,
    LOG_COLUMNS,
)
from main_study_runner.log.format_summary import format_summary
from main_study_runner.paths.dataset_paths import dataset_paths
from main_study_runner.processing.run_dataset import run_dataset
from main_study_runner.recordings.read_recordings import read_recordings
from main_study_runner.recordings.select_recordings import select_recordings
from xai_audio_deepfake_shortcuts_audit.utils.find_repo_root import find_repo_root

PROGRAM = "main-study-runner"


def main(argv: list[str] | None = None) -> int:
    """Command line of the main-study runner: check the settings and run the chosen datasets.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: Exit code: 0 if every step is done or skipped, 1 on an error of a step or a
        failed check before the start (argparse exits with 2 on wrong arguments).
    """
    parser = argparse.ArgumentParser(
        prog="python -m main_study_runner",
        description="Write all modified files of the main study (docs/experiment_plan.md, "
        "section 3) with audio-modifier: every run for every recording of the list, one "
        "report and one runner log per dataset. Run it from the repo root.",
        epilog="A step whose file exists and has an 'ok' row is skipped, so the same command "
        "continues an interrupted run. Use the same --output-dir text every time (the paths in "
        "the reports are compared as text).",
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    parser.add_argument(
        "--recordings",
        required=True,
        metavar="PATH.csv",
        help="list of recordings of notebook 12a (main_study_recordings.csv)",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        action="append",
        choices=[*DATASETS, "all"],
        help="dataset to run; repeat it for several, or 'all'",
    )
    parser.add_argument(
        "--limit",
        type=int,
        metavar="N",
        help="only the first N recordings per label of each dataset (trial run); needs "
        "--output-dir and --reports-dir other than the defaults",
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        help=f"folder of the audio files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--reports-dir",
        metavar="DIR",
        help=f"folder of the reports and runner logs (default: {DEFAULT_REPORTS_DIR})",
    )
    args = parser.parse_args(argv)

    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        if args.output_dir is None or args.reports_dir is None:
            parser.error("--limit needs --output-dir and --reports-dir (a trial folder)")
        defaults = {DEFAULT_OUTPUT_DIR.resolve(), DEFAULT_REPORTS_DIR.resolve()}
        if {Path(args.output_dir).resolve(), Path(args.reports_dir).resolve()} & defaults:
            parser.error("--limit must not write into the default folders of the full run")
    output_dir = Path(args.output_dir) if args.output_dir is not None else DEFAULT_OUTPUT_DIR
    reports_dir = Path(args.reports_dir) if args.reports_dir is not None else DEFAULT_REPORTS_DIR
    datasets = DATASETS if "all" in args.dataset else [d for d in DATASETS if d in args.dataset]

    try:
        cwd = Path.cwd()
        if find_repo_root(cwd) != cwd:
            raise ValueError(f"run it from the repo root, not from {cwd}")
        if audio_modifier.__version__ != EXPECTED_AUDIO_MODIFIER_VERSION:
            raise ValueError(
                f"audio-modifier {audio_modifier.__version__} is installed, the main study "
                f"needs {EXPECTED_AUDIO_MODIFIER_VERSION}"
            )
        recordings = select_recordings(read_recordings(args.recordings), datasets, args.limit)
        missing = [path for path in recordings["path"] if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} input files not found, e.g. {missing[0]}")
        for dataset in datasets:
            paths = dataset_paths(reports_dir, dataset)
            check_report_header(paths["report"], REPORT_COLUMNS)
            check_report_header(paths["log"], LOG_COLUMNS)
    except (OSError, ValueError) as error:
        print(f"{PROGRAM}: error: {error}", file=sys.stderr)
        return 1

    print(
        f"{PROGRAM} {__version__}, audio-modifier {audio_modifier.__version__}: "
        f"{len(recordings)} recordings of {len(datasets)} dataset(s), audio files in "
        f"{output_dir}, reports in {reports_dir}",
        flush=True,
    )
    start = time.perf_counter()
    counts = {}
    for dataset in datasets:
        counts[dataset] = run_dataset(recordings, dataset, output_dir, reports_dir)
    print(format_summary(counts, time.perf_counter() - start))

    failed = sum(
        steps[step][result]
        for steps in counts.values()
        for step in steps
        for result in ("error", "crash")
    )
    return 1 if failed else 0
