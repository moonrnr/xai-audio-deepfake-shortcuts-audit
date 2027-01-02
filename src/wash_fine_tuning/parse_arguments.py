import argparse

from wash_fine_tuning import __version__
from wash_fine_tuning.config import (
    BACKGROUNDS,
    DEFAULT_AUDIO_DIR,
    DEFAULT_MODEL_REPO,
    METHODS,
    PARTS,
)

PROGRAM = "wash-fine-tuning"


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Command line options (without torch, so --help and the tests work without it).

    args.parts and args.maps are put in the order of config.PARTS and config.METHODS.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: The options (argparse exits with 2 on wrong arguments).
    """
    parser = argparse.ArgumentParser(
        prog="python -m wash_fine_tuning",
        description="Scores and explanation maps of AASIST-L for the recordings of a list. "
        "Scores: with and without silence (identity, trim_both), modes original and full. "
        "Maps: version identity, mode original, grid main, as in run 03. Run it from the "
        "project folder. It only runs the model and writes files.",
        epilog="The part scores is skipped when its file has all rows with status ok; "
        "otherwise the whole part is computed again and the file is replaced. A map that exists "
        "is skipped, so the same command continues an interrupted run. A score file with "
        "recordings that are not in the list stops the program before anything is changed.",
        # no short forms: an old --model must stop, not be read as --model-repo
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    parser.add_argument(
        "--recordings",
        required=True,
        metavar="PATH.csv",
        help="list of recordings with the columns dataset, file_id and label (e.g. a list of "
        "notebook 19a); every recording is read from its own dataset",
    )
    parser.add_argument(
        "--parts",
        required=True,
        nargs="+",
        choices=PARTS,
        help="what to compute: scores, maps",
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        choices=METHODS,
        help="methods of the part maps: grad_cam, ig (200 steps), feature_ablation; ig and "
        "feature_ablation with the backgrounds zeros and noise; raw files only for grad_cam",
    )
    parser.add_argument(
        "--backgrounds",
        nargs="+",
        choices=BACKGROUNDS,
        help="backgrounds of ig and feature_ablation (default: zeros noise); only with one of them",
    )
    parser.add_argument(
        "--weights",
        metavar="epoch_<k>.pt",
        help="a saved epoch of python -m wash_fine_tuning.training instead of the weights of the "
        "authors (the model is built with the authors' code first); the folder of the model in "
        "--output-dir then belongs to these weights (weights.json)",
    )
    parser.add_argument("--output-dir", required=True, metavar="DIR", help="CSV results")
    parser.add_argument(
        "--raw-dir", metavar="DIR", help="raw Grad-CAM results (only with the part maps)"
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
        "--limit",
        type=int,
        metavar="N",
        help="short test: only the first N recordings per dataset and label of the list",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="default: cuda")
    args = parser.parse_args(argv)

    args.parts = [part for part in PARTS if part in args.parts]
    if "maps" in args.parts and not args.maps:
        parser.error("the part maps needs --maps")
    if args.maps and "maps" not in args.parts:
        parser.error("--maps is only used by the part maps")
    if "maps" in args.parts and args.raw_dir is None:
        parser.error("the part maps needs --raw-dir")
    if args.raw_dir is not None and "maps" not in args.parts:
        parser.error("--raw-dir is only used by the part maps")
    args.maps = [method for method in METHODS if method in (args.maps or [])]
    if args.backgrounds and not {"ig", "feature_ablation"} & set(args.maps):
        parser.error("--backgrounds is only used by the maps ig and feature_ablation")
    args.backgrounds = [b for b in BACKGROUNDS if b in (args.backgrounds or BACKGROUNDS)]
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args
