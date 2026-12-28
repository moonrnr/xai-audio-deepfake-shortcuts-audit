import argparse

from main_study_explainer import __version__
from main_study_explainer.config import (
    BACKGROUNDS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_RECORDINGS_PATH,
    EXTRA_METHODS,
    GRIDS,
    IG_DEFAULT_STEPS,
    METHODS,
    MODELS,
    PATH_ALPHAS,
)
from main_study_runner.config import DEFAULT_OUTPUT_DIR as DEFAULT_AUDIO_DIR
from main_study_runner.config import RUNS
from main_study_scorer.config import DEFAULT_SCORES_DIR

PROGRAM = "main-study-explainer"


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Command line options of the explainer (without torch, so --help and the tests work
    without it).

    Besides the options it sets args.methods (--method all = config.METHODS, otherwise the given
    methods in their order) and args.backgrounds (--background all = config.BACKGROUNDS).

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: The options (argparse exits with 2 on wrong arguments).
    """
    parser = argparse.ArgumentParser(
        prog="python -m main_study_explainer",
        description="Explanation maps of one detector (occlusion, Integrated Gradients, "
        "Grad-CAM and feature ablation with captum) on a common time x frequency grid: one "
        "small CSV file per map, a log with one row per map. Run it from the repo root.",
        epilog="A map whose file already exists is skipped, so the same command continues an "
        "interrupted run. An error of one map is written to the log and the program goes on.",
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    parser.add_argument("--model", required=True, choices=list(MODELS), help="model to explain")
    parser.add_argument(
        "--method",
        nargs="+",
        choices=[*METHODS, *EXTRA_METHODS, "all"],
        default=["all"],
        help=f"one or more methods (default: all = {' '.join(METHODS)})",
    )
    parser.add_argument(
        "--background",
        choices=[*BACKGROUNDS, "all"],
        default="all",
        help="background of occlusion and ig (default: all); Grad-CAM has none",
    )
    parser.add_argument(
        "--grid",
        choices=list(GRIDS),
        default="main",
        help="grid (default: main = 0.1 s x 500 Hz; fine = 0.05 s x 250 Hz; "
        "10 times longer time steps for sonics_120s)",
    )
    parser.add_argument(
        "--mode",
        choices=["original", "full"],
        default="original",
        help="input of the speech models (default: original); SONICS: only original",
    )
    parser.add_argument(
        "--recordings",
        metavar="PATH.csv",
        default=DEFAULT_RECORDINGS_PATH,
        help=f"list of recordings (default: {DEFAULT_RECORDINGS_PATH}); speech "
        "models take the speech recordings, SONICS models the songs",
    )
    parser.add_argument(
        "--audio-dir",
        metavar="DIR",
        default=DEFAULT_AUDIO_DIR,
        help=f"folder with <dataset>/<variant>/<file_id>.wav (default: {DEFAULT_AUDIO_DIR})",
    )
    parser.add_argument(
        "--variant",
        choices=list(RUNS),
        default="identity",
        help="which version of the recordings is read: a run of the modification study "
        "(default: identity = unmodified)",
    )
    parser.add_argument(
        "--model-repo",
        metavar="DIR",
        help="folder of the authors' repository of the model (default: "
        + ", ".join(f"{name}: {model['default_repo']}" for name, model in MODELS.items())
        + ")",
    )
    parser.add_argument(
        "--scores-dir",
        metavar="DIR",
        default=DEFAULT_SCORES_DIR,
        help=f"scorer results for --check-stft (default: {DEFAULT_SCORES_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        default=DEFAULT_OUTPUT_DIR,
        help=f"maps, logs and check tables (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="also save the raw results as .npz in --raw-dir",
    )
    parser.add_argument(
        "--raw-dir",
        metavar="DIR",
        default=DEFAULT_RAW_DIR,
        help=f"folder of the raw results of --save-raw (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--check-stft",
        action="store_true",
        help="only check that the STFT and back does not change the scores "
        "(and captum Occlusion = own way for three cells), then stop",
    )
    parser.add_argument(
        "--check-path",
        action="store_true",
        help="only print and save the score of background + a * (recording - background) for "
        "a in " + ", ".join(map(str, PATH_ALPHAS)) + " and both backgrounds, then stop",
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=IG_DEFAULT_STEPS,
        metavar="N",
        help=f"number of steps of Integrated Gradients (default: {IG_DEFAULT_STEPS}, map name "
        "ig); another number gets its own map name, e.g. ig_200",
    )
    parser.add_argument(
        "--limit", type=int, metavar="N", help="only the first N recordings of the model"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="default: cuda")
    args = parser.parse_args(argv)
    if args.mode not in MODELS[args.model]["modes"]:
        parser.error(f"{args.model} has no mode {args.mode}")
    if "all" in args.method and len(args.method) > 1:
        parser.error("--method all cannot be combined with other methods")
    if args.check_stft and args.check_path:
        parser.error("use --check-stft or --check-path, not both")
    args.methods = METHODS if args.method == ["all"] else list(dict.fromkeys(args.method))
    if args.ig_steps < 1:
        parser.error("--ig-steps must be at least 1")
    if args.ig_steps != IG_DEFAULT_STEPS and "ig" not in args.methods:
        parser.error("--ig-steps is only used by the method ig")
    args.backgrounds = BACKGROUNDS if args.background == "all" else [args.background]
    return args
