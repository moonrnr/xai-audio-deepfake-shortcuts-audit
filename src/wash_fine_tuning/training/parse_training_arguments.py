import argparse

from wash_fine_tuning import __version__
from wash_fine_tuning.config import (
    BATCH_SIZE,
    BATCHNORM_SETTINGS,
    DEFAULT_MODEL_REPO,
    DEFAULT_MODELS_DIR,
    DEFAULT_TRAINING_AUDIO_DIR,
    DEFAULT_TRAINING_RESULTS_DIR,
    DEPENDENCE_NOTE,
    LEARNING_RATE,
)

PROGRAM = "wash-fine-tuning-training"


def parse_training_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Command line of the training (without torch, so --help and the tests work without it).

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: The options (argparse exits with 2 on wrong arguments).
    """
    parser = argparse.ArgumentParser(
        prog="python -m wash_fine_tuning.training",
        description="Fine-tuning of AASIST-L from the weights of the authors (plan, section 8): "
        "loss = cross-entropy + strength x mean silence share of the Grad-CAM maps of the batch. "
        "Run it from the project folder.",
        epilog="After every epoch the model is saved; the same command continues after the last "
        "saved epoch. A folder with a run of other settings stops the program.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    parser.add_argument("--recordings", required=True, metavar="PATH.csv", help="e.g. train_5160")
    parser.add_argument(
        "--run", required=True, metavar="NAME", help="name of the run, e.g. trial_1"
    )
    parser.add_argument(
        "--measure",
        metavar="PATH.csv",
        help="list of recordings of the subset dev (e.g. dev_2000) measured before the training "
        "(epoch 0) and after every epoch: measurements.csv, and the dependence on silence in "
        f"dependence.csv: {DEPENDENCE_NOTE}",
    )
    parser.add_argument("--epochs", required=True, type=int, metavar="N", help="number of epochs")
    parser.add_argument(
        "--strength", type=float, default=0.0, help="penalty strength (default 0: no penalty)"
    )
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--batchnorm",
        choices=BATCHNORM_SETTINGS,
        default="stored",
        help="stored = the mean values of the authors (default); updated = computed again",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, metavar="N", help="short test: N per label")
    parser.add_argument("--audio-dir", default=DEFAULT_TRAINING_AUDIO_DIR, metavar="DIR")
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO, metavar="DIR")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, metavar="DIR")
    parser.add_argument("--results-dir", default=DEFAULT_TRAINING_RESULTS_DIR, metavar="DIR")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    # only for check_training.py: stop after this epoch, as if the run was interrupted
    parser.add_argument("--stop-after", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be at least 1")
    if args.strength < 0 or args.learning_rate <= 0:
        parser.error("--strength must be at least 0 and --learning-rate above 0")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def run_settings(args: argparse.Namespace) -> dict:
    """The settings of a run that must be the same when it is continued (JSON values); the
    folders of the models and results, the device and --stop-after are not settings."""
    return {
        "recordings": str(args.recordings),
        "measure": None if args.measure is None else str(args.measure),
        "audio_dir": str(args.audio_dir),
        "model_repo": str(args.model_repo),
        "epochs": args.epochs,
        "strength": args.strength,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "batchnorm": args.batchnorm,
        "seed": args.seed,
        "limit": args.limit,
    }
