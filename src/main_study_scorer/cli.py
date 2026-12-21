import argparse
import sys
import time
from pathlib import Path

from main_study_runner.config import DATASETS, DEFAULT_OUTPUT_DIR, DEFAULT_REPORTS_DIR
from main_study_runner.paths.dataset_paths import dataset_paths
from main_study_runner.recordings.read_recordings import read_recordings
from main_study_runner.recordings.select_recordings import select_recordings
from main_study_scorer import __version__
from main_study_scorer.audio.read_audio import read_audio
from main_study_scorer.config import (
    DEFAULT_RECORDINGS_PATH,
    DEFAULT_SCORES_DIR,
    LOG_COLUMNS,
    MODELS,
    MODES,
    SCORE_COLUMNS,
    UNKNOWN_COMMIT,
)
from main_study_scorer.inputs.build_input_list import build_input_list
from main_study_scorer.inputs.local_audio_path import local_audio_path
from main_study_scorer.log.log_csv_path import log_csv_path
from main_study_scorer.output.check_csv_header import check_csv_header
from main_study_scorer.output.format_summary import format_summary
from main_study_scorer.output.score_csv_path import score_csv_path
from main_study_scorer.processing.check_determinism import check_determinism
from main_study_scorer.processing.score_dataset import score_dataset
from main_study_scorer.provenance.check_patched_repo import check_patched_repo
from main_study_scorer.provenance.git_commit import git_commit
from main_study_scorer.provenance.sha256_file import sha256_file
from main_study_scorer.provenance.weights_path import weights_path
from xai_audio_deepfake_shortcuts_audit.utils.find_repo_root import find_repo_root

PROGRAM = "main-study-scorer"


def main(argv: list[str] | None = None) -> int:
    """Command line of the main-study scorer: check the settings, load the model once and score
    the chosen datasets in the chosen modes.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: Exit code: 0 if every file is scored or skipped, 1 on an error of a file, a failed
        check before the start or a failed determinism check (argparse exits with 2 on wrong
        arguments).
    """
    parser = argparse.ArgumentParser(
        prog="python -m main_study_scorer",
        description="Score the modified files of the main study (docs/experiment_plan.md, "
        "section 7, step 2) with one detector: one score file per model and dataset, one row "
        "per file and mode, and next to it a log file with one row per dataset and run of the "
        "scorer. Run it from the repo root. No EER or other analysis.",
        epilog="A (mode, run, file_id) that already has an 'ok' row in the score file is "
        "skipped, so the same command continues an interrupted run; error rows are scored "
        "again. A score or log file with another header (an older format) stops the program.",
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    parser.add_argument("--model", required=True, choices=list(MODELS), help="model to run")
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=MODES,
        help="mode(s): original (the authors' input: cut / repeat, for SONICS the authors' "
        "window) and / or full (whole recording); default: every mode of the model (speech "
        "models: both; SONICS: original, it has no full mode)",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        action="append",
        choices=[*DATASETS, "all"],
        help="dataset to score; repeat it for several, or 'all' (every dataset of the model)",
    )
    parser.add_argument(
        "--audio-dir",
        metavar="DIR",
        default=DEFAULT_OUTPUT_DIR,
        help=f"folder of the audio files of the full run; replaces {DEFAULT_OUTPUT_DIR} of the "
        "report paths (default: the same folder)",
    )
    parser.add_argument(
        "--model-repo",
        metavar="DIR",
        help="folder of the authors' repository of the model (default: "
        + ", ".join(f"{name}: {model['default_repo']}" for name, model in MODELS.items())
        + ")",
    )
    parser.add_argument(
        "--weights",
        metavar="PATH",
        help="weights file of the model (default: "
        + ", ".join(
            f"{name}: {weights_path(name, '<model-repo>')}"
            for name, model in MODELS.items()
            if model.get("weights_option", True)
        )
        + "); its SHA-256 must still be the value of the plan for this model, so this option "
        "changes only where the file is, never which weights are used; not available for "
        + "; ".join(
            f"{name} ({model['weights_note']})"
            for name, model in MODELS.items()
            if not model.get("weights_option", True)
        ),
    )
    parser.add_argument(
        "--recordings",
        metavar="PATH.csv",
        default=DEFAULT_RECORDINGS_PATH,
        help=f"list of recordings of notebook 12a (default: {DEFAULT_RECORDINGS_PATH})",
    )
    parser.add_argument(
        "--reports-dir",
        metavar="DIR",
        default=DEFAULT_REPORTS_DIR,
        help=f"folder of the runner reports (default: {DEFAULT_REPORTS_DIR})",
    )
    parser.add_argument(
        "--scores-dir",
        metavar="DIR",
        help="folder of the score and log files; each model writes into its own subfolder "
        f"(e.g. 01_aasist/) (default: {DEFAULT_SCORES_DIR})",
    )
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda", help="default: cuda (cpu: tests)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        metavar="N",
        help="only the first N recordings per label of each dataset, with all their runs "
        "(trial); needs --scores-dir other than the default",
    )
    args = parser.parse_args(argv)

    model_config = MODELS[args.model]
    if args.weights is not None and not model_config.get("weights_option", True):
        parser.error(
            f"--weights is not available for {args.model}: the weights are "
            f"{model_config['weights']} and {model_config['weights_note']}"
        )
    # default: every mode of the model (speech models: original and full; SONICS: original)
    chosen_modes = args.mode if args.mode is not None else model_config["modes"]
    modes = [mode for mode in MODES if mode in chosen_modes]
    wrong_modes = [mode for mode in modes if mode not in model_config["modes"]]
    if wrong_modes:
        note = f": {model_config['mode_note']}" if "mode_note" in model_config else ""
        parser.error(f"{args.model} has no mode(s) {wrong_modes}{note}")
    if "all" in args.dataset:
        datasets = model_config["datasets"]
    else:
        datasets = [dataset for dataset in DATASETS if dataset in args.dataset]
    wrong_datasets = [dataset for dataset in datasets if dataset not in model_config["datasets"]]
    if wrong_datasets:
        parser.error(f"{args.model} does not score {wrong_datasets}")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        if (
            args.scores_dir is None
            or Path(args.scores_dir).resolve() == DEFAULT_SCORES_DIR.resolve()
        ):
            parser.error("--limit needs --scores-dir other than the default (a trial folder)")
    scores_dir = Path(args.scores_dir) if args.scores_dir is not None else DEFAULT_SCORES_DIR
    repo = Path(args.model_repo) if args.model_repo is not None else model_config["default_repo"]
    weights = weights_path(args.model, repo, args.weights)

    # checks without torch, so a wrong setting stops the program before the model is loaded
    try:
        cwd = Path.cwd()
        if find_repo_root(cwd) != cwd:
            raise ValueError(f"run it from the repo root, not from {cwd}")
        recordings = read_recordings(args.recordings)
        selected = select_recordings(recordings, datasets, args.limit)
        inputs = {}
        for dataset in datasets:
            rows = build_input_list(
                dataset_paths(args.reports_dir, dataset)["report"], recordings, dataset
            )
            keep = set(selected.loc[selected["dataset"] == dataset, "file_id"])
            inputs[dataset] = rows[rows["file_id"].isin(keep)].reset_index(drop=True)
            # no mixing of formats: an existing score or log file must have today's header
            check_csv_header(score_csv_path(scores_dir, args.model, dataset), SCORE_COLUMNS)
            check_csv_header(log_csv_path(scores_dir, args.model, dataset), LOG_COLUMNS)
        missing = [
            path
            for rows in inputs.values()
            for path in rows["path"]
            if not local_audio_path(path, args.audio_dir).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} audio files not found in {args.audio_dir}, e.g. "
                f"{local_audio_path(missing[0], args.audio_dir)}"
            )
        # always the value of the plan, also for a file given with --weights
        weights_sha256 = sha256_file(weights)
        if weights_sha256 != model_config["weights_sha256"]:
            raise ValueError(
                f"SHA-256 of {weights} is {weights_sha256}, the plan expects "
                f"{model_config['weights_sha256']} for {args.model}"
            )
        # wav2vec models: also XLS-R, the file the authors' code opens (through the symlink);
        # in the log both values, "<fine-tuned model>+<XLS-R>"
        if "xlsr" in model_config:
            xlsr_sha256 = sha256_file(repo / model_config["xlsr"])
            if xlsr_sha256 != model_config["xlsr_sha256"]:
                raise ValueError(
                    f"SHA-256 of {repo / model_config['xlsr']} is {xlsr_sha256}, the plan "
                    f"expects {model_config['xlsr_sha256']} (XLS-R 300M)"
                )
            weights_sha256 = f"{weights_sha256}+{xlsr_sha256}"
        # SONICS models: also config.json of the checkpoint, read by the model; in the log both
        # values, "<pytorch_model.bin>+<config.json>"
        if "hf_config" in model_config:
            hf_config_sha256 = sha256_file(model_config["hf_config"])
            if hf_config_sha256 != model_config["hf_config_sha256"]:
                raise ValueError(
                    f"SHA-256 of {model_config['hf_config']} is {hf_config_sha256}, the plan "
                    f"expects {model_config['hf_config_sha256']} for {args.model}"
                )
            weights_sha256 = f"{weights_sha256}+{hf_config_sha256}"
        if "patched_files" in model_config:
            # patched on purpose (bundled fairseq): commit, list of modified files and their
            # content; no git stops the program; in the log "<commit>+patch"
            commit = check_patched_repo(repo, model_config)
        else:
            commit = git_commit(repo)
            if commit == UNKNOWN_COMMIT:
                print(
                    f"{PROGRAM}: warning: {repo} has no git, the commit is not checked",
                    flush=True,
                )
            elif commit != model_config["repo_commit"]:
                raise ValueError(
                    f"{repo} is at {commit}, the plan expects {model_config['repo_commit']} "
                    "without local changes"
                )
    except (OSError, ValueError) as error:
        print(f"{PROGRAM}: error: {error}", file=sys.stderr)
        return 1

    # torch is imported only from here on (models/)
    from main_study_scorer.models.device_info import device_info
    from main_study_scorer.models.load_model import load_model
    from main_study_scorer.models.set_determinism import set_determinism

    try:
        set_determinism()
        info = device_info(args.device)
        start = time.perf_counter()
        model, predict = load_model(args.model, repo, weights, args.device)
        print(
            f"{PROGRAM} {__version__}: {args.model} loaded in {time.perf_counter() - start:.1f} s "
            f"on {info['device']} (torch {info['torch_version']}, CUDA {info['cuda_version']}, "
            f"cuDNN {info['cudnn_version']}); weights {weights_sha256[:12]}..., repo {commit}",
            flush=True,
        )
        first = next(rows for rows in inputs.values() if len(rows))
        first_path = local_audio_path(first["path"].iloc[0], args.audio_dir)
        scores = check_determinism(
            model,
            predict,
            read_audio(first_path),
            modes,
            args.model,
            args.device,
        )
        print(f"Determinism check: ok ({first_path.name}, two equal scores per mode: {scores})")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"{PROGRAM}: error: {error}", file=sys.stderr)
        return 1

    run_info = {
        "scorer_version": __version__,
        **info,
        "weights_sha256": weights_sha256,
        "model_repo_commit": commit,
        "determinism_check": "ok",  # a failed check stopped the program above
    }
    print(
        f"Scoring {sum(len(rows) for rows in inputs.values())} files of {len(datasets)} "
        f"dataset(s) in mode(s) {', '.join(modes)}; scores in {scores_dir}",
        flush=True,
    )
    start = time.perf_counter()
    counts = {}
    for dataset in datasets:
        counts[dataset] = score_dataset(
            inputs[dataset],
            args.model,
            dataset,
            modes,
            model,
            predict,
            args.audio_dir,
            score_csv_path(scores_dir, args.model, dataset),
            log_csv_path(scores_dir, args.model, dataset),
            run_info,
            args.device,
        )
    print(format_summary(counts, time.perf_counter() - start))
    failed = sum(
        counter["error"] for modes_counts in counts.values() for counter in modes_counts.values()
    )
    return 1 if failed else 0
