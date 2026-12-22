import argparse

from main_study_explainer import __version__
from main_study_explainer.check.check_stft import check_stft
from main_study_explainer.config import (
    BACKGROUNDS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_RECORDINGS_PATH,
    GRIDS,
    METHODS,
    MODELS,
)
from main_study_explainer.inputs.recordings_for_model import recordings_for_model
from main_study_explainer.processing.explain_recording import explain_recording
from main_study_explainer.torch_model.prepare_for_gradients import prepare_for_gradients
from main_study_runner.config import DEFAULT_OUTPUT_DIR as DEFAULT_AUDIO_DIR
from main_study_scorer.config import DEFAULT_SCORES_DIR
from main_study_scorer.models.device_info import device_info
from main_study_scorer.models.load_model import load_model
from main_study_scorer.models.set_determinism import set_determinism
from main_study_scorer.provenance.weights_path import weights_path

PROGRAM = "main-study-explainer"


def main(argv: list[str] | None = None) -> int:
    """Command line of the main-study explainer: load one model and write the explanation maps
    of its recordings (or, with --check-stft, only check the STFT and stop).

    torch and captum are imported only inside the functions that need them, so --help works
    without them.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: Exit code: 0 if every map is written or skipped (or the check is ALL OK), 1 if a
        map had an error or the check found a problem (argparse exits with 2 on wrong
        arguments).
    """
    parser = argparse.ArgumentParser(
        prog="python -m main_study_explainer",
        description="Explanation maps of one detector (occlusion, Integrated Gradients, "
        "Grad-CAM with captum) on a common time x frequency grid: one small CSV file per map, "
        "a log with one row per map. Run it from the repo root.",
        epilog="A map whose file already exists is skipped, so the same command continues an "
        "interrupted run. An error of one map is written to the log and the program goes on.",
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    parser.add_argument("--model", required=True, choices=list(MODELS), help="model to explain")
    parser.add_argument(
        "--method", choices=[*METHODS, "all"], default="all", help="method (default: all)"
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
        help=f"folder with <dataset>/identity/<file_id>.wav (default: {DEFAULT_AUDIO_DIR})",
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
        help=f"also save the raw results as .npz in {DEFAULT_RAW_DIR}",
    )
    parser.add_argument(
        "--check-stft",
        action="store_true",
        help="only check that the STFT and back does not change the scores "
        "(and captum Occlusion = own way for three cells), then stop",
    )
    parser.add_argument(
        "--limit", type=int, metavar="N", help="only the first N recordings of the model"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="default: cuda")
    args = parser.parse_args(argv)
    if args.mode not in MODELS[args.model]["modes"]:
        parser.error(f"{args.model} has no mode {args.mode}")
    args.methods = METHODS if args.method == "all" else [args.method]
    args.backgrounds = BACKGROUNDS if args.background == "all" else [args.background]

    recordings = recordings_for_model(args.recordings, args.model, args.limit)
    print(f"{PROGRAM} {__version__}: {args.model}, {len(recordings)} recordings", flush=True)
    set_determinism()
    info = device_info(args.device)
    repo = args.model_repo or MODELS[args.model]["default_repo"]
    model, predict = load_model(args.model, repo, weights_path(args.model, repo), args.device)
    # before the check, so the check also shows that it does not change the scores
    prepare_for_gradients(model, args.model)
    if args.check_stft:
        return 0 if check_stft(model, predict, args.model, recordings, args) else 1

    # imported only here: captum is needed only where the maps are computed
    import captum

    run_info = {
        "explainer_version": __version__,
        "torch_version": info["torch_version"],
        "captum_version": captum.__version__,
        "device": info["device"],
    }
    errors = 0
    for recording in recordings.itertuples():
        errors += explain_recording(recording, model, args.model, args, run_info)
    print(f"done: {errors} errors", flush=True)
    return 1 if errors else 0
