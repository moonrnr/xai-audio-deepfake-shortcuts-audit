from pathlib import Path

from main_study_scorer.provenance.git_commit import git_commit
from wash_fine_tuning import __version__
from wash_fine_tuning.config import MAP_VERSION, MEASURE_SUBSET, MODEL, REPO_COMMIT
from wash_fine_tuning.inputs.missing_files import missing_files
from wash_fine_tuning.training.parse_training_arguments import (
    PROGRAM,
    parse_training_arguments,
    run_settings,
)
from wash_fine_tuning.training.run_files import check_settings, run_paths
from wash_fine_tuning.training.train_recordings import train_recordings
from xai_audio_deepfake_shortcuts_audit.utils.find_repo_root import find_repo_root


def main(argv: list[str] | None = None) -> int:
    """Command line of the training: check the list, the files and the settings without torch,
    then train (train_run).

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: Exit code: 0 after the last epoch, 1 on an error or a loss that is not finite.
    """
    args = parse_training_arguments(argv)
    settings = run_settings(args)
    paths = run_paths(args.models_dir, args.results_dir, args.run)
    try:
        cwd = Path.cwd()
        if find_repo_root(cwd) != cwd:
            raise ValueError(f"run it from the project folder, not from {cwd}")
        recordings = train_recordings(args.recordings, args.limit)
        # only the recordings with silence are trained on (the trim_both files are not needed)
        missing = [
            path
            for path in missing_files(args.audio_dir, recordings, args.model_repo, MODEL)
            if path.parent.name != "trim_both"
        ]
        measure = None
        if args.measure is not None:
            # the measurement needs both versions (with and without silence)
            measure = train_recordings(args.measure, None, MEASURE_SUBSET)
            if measure["label"].nunique() < 2:
                raise ValueError(f"{args.measure}: the measurement needs bona fide and spoof")
            missing += missing_files(args.audio_dir, measure, args.model_repo, MODEL)
        if missing:
            listed = "\n  ".join(str(path) for path in missing[:10])
            raise FileNotFoundError(f"{len(missing)} files are missing, e.g.:\n  {listed}")
        commit = git_commit(args.model_repo)
        if commit != REPO_COMMIT:
            raise ValueError(f"{args.model_repo} is at {commit}, expected {REPO_COMMIT}")
        new = check_settings(paths["settings"], settings, __version__)
    except (OSError, ValueError) as error:
        print(f"{PROGRAM}: error: {error}", flush=True)
        return 1
    print(
        f"{PROGRAM} {__version__}: run {args.run} ({'new' if new else 'continued'}), "
        f"{len(recordings)} recordings of {args.recordings} ({MAP_VERSION}), measurement: "
        f"{'none' if measure is None else f'{len(measure)} recordings of {args.measure}'}, "
        f"settings {settings}; models in {paths['models']}, steps in {paths['steps']}",
        flush=True,
    )

    # torch is imported only from here on (inside the functions that need it)
    from wash_fine_tuning.training.train_run import TrainingStopped, train_run

    try:
        train_run(args, settings, recordings, paths, measure, stop_after=args.stop_after)
    except TrainingStopped as error:
        print(f"{PROGRAM}: stopped: {error}", flush=True)
        return 1
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"{PROGRAM}: error: {error}", flush=True)
        return 1
    print(f"{PROGRAM}: end of run {args.run}", flush=True)
    return 0
