import argparse
from pathlib import Path

from wash_fine_tuning import __version__
from wash_fine_tuning.config import (
    DEFAULT_AUDIO_DIR,
    DEFAULT_MODEL_REPO,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_DIR,
    LIST_D_PATH,
    MODELS,
    PARTS,
    RANDOM_LIST_PATH,
)

PROGRAM = "wash-fine-tuning"


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Command line options (without torch, so --help and the tests work without it).

    Besides the options it sets args.parts: the chosen parts (default: every part of the model)
    in the order of config.PARTS.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: The options (argparse exits with 2 on wrong arguments).
    """
    parser = argparse.ArgumentParser(
        prog="python -m wash_fine_tuning",
        description="Stage 1 of docs/wash_fine_tuning_plan.md for one model: scores of list D "
        "with and without silence (modes original and full), Grad-CAM maps of the recordings "
        "with silence and the time of one map of every method. Run it from the project folder. "
        "It only runs the model and writes files; no EER, no analysis.",
        epilog="A part scores or times is skipped when its file has all rows with status ok; "
        "otherwise the whole part is computed again and the file is replaced. A map that exists "
        "is skipped, so the same command continues an interrupted run.",
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    parser.add_argument("--model", required=True, choices=list(MODELS), help="model to run")
    parser.add_argument(
        "--part",
        nargs="+",
        choices=PARTS,
        help="part(s) (default: every part of the model: "
        + "; ".join(f"{name}: {' '.join(model['parts'])}" for name, model in MODELS.items())
        + ")",
    )
    parser.add_argument(
        "--model-repo",
        metavar="DIR",
        default=DEFAULT_MODEL_REPO,
        help=f"the authors' repository clovaai/aasist (default: {DEFAULT_MODEL_REPO})",
    )
    parser.add_argument(
        "--audio-dir",
        metavar="DIR",
        default=DEFAULT_AUDIO_DIR,
        help=f"folder with <dataset>/<version>/<file_id>.wav (default: {DEFAULT_AUDIO_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        default=DEFAULT_OUTPUT_DIR,
        help=f"CSV results, one subfolder per model (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--raw-dir",
        metavar="DIR",
        default=DEFAULT_RAW_DIR,
        help=f"raw Grad-CAM results (.npz), one subfolder per model (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--list-d",
        metavar="PATH.csv",
        default=LIST_D_PATH,
        help=f"list of notebook 12a (default: {LIST_D_PATH})",
    )
    parser.add_argument(
        "--random-list",
        metavar="PATH.csv",
        default=RANDOM_LIST_PATH,
        help=f"list of notebook 15a (default: {RANDOM_LIST_PATH})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        metavar="N",
        help="short test: only the first N recordings per label in every part; needs "
        "--output-dir and --raw-dir other than the defaults",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="default: cuda")
    args = parser.parse_args(argv)

    model_parts = MODELS[args.model]["parts"]
    chosen = args.part if args.part is not None else model_parts
    wrong = [part for part in chosen if part not in model_parts]
    if wrong:
        parser.error(f"{args.model} has no part(s) {wrong} (its parts: {' '.join(model_parts)})")
    args.parts = [part for part in PARTS if part in chosen]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        defaults = [
            Path(args.output_dir).resolve() == DEFAULT_OUTPUT_DIR.resolve(),
            Path(args.raw_dir).resolve() == DEFAULT_RAW_DIR.resolve(),
        ]
        if any(defaults):
            parser.error("--limit needs --output-dir and --raw-dir other than the defaults")
    return args
