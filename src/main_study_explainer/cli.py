from pathlib import Path

from main_study_explainer import __version__
from main_study_explainer.check.check_path import check_path
from main_study_explainer.check.check_stft import check_stft
from main_study_explainer.config import MODELS
from main_study_explainer.inputs.recordings_for_model import recordings_for_model
from main_study_explainer.output.check_variant_file import check_variant_file
from main_study_explainer.parse_arguments import PROGRAM, parse_arguments
from main_study_explainer.processing.explain_recording import explain_recording
from main_study_explainer.torch_model.prepare_for_gradients import prepare_for_gradients
from main_study_scorer.models.device_info import device_info
from main_study_scorer.models.load_model import load_model
from main_study_scorer.models.set_determinism import set_determinism
from main_study_scorer.provenance.weights_path import weights_path


def main(argv: list[str] | None = None) -> int:
    """Command line of the main-study explainer: load one model and write the explanation maps
    of its recordings (or, with --check-stft or --check-path, only check and stop).

    torch and captum are imported only inside the functions that need them, so --help works
    without them.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: Exit code: 0 if every map is written or skipped (or the check is ALL OK, or
        --check-path had no error), 1 if a map had an error, the check found a problem or
        the output folder holds the maps of another --variant (check_variant_file)
        (argparse exits with 2 on wrong arguments; the options: parse_arguments).
    """
    args = parse_arguments(argv)

    recordings = recordings_for_model(args.recordings, args.model, args.limit)
    print(
        f"{PROGRAM} {__version__}: {args.model}, {len(recordings)} recordings, "
        f"variant {args.variant}",
        flush=True,
    )
    try:
        check_variant_file(Path(args.output_dir) / MODELS[args.model]["folder"], args.variant)
    except ValueError as error:
        print(f"ERROR: {error}", flush=True)
        return 1
    set_determinism()
    info = device_info(args.device)
    repo = args.model_repo or MODELS[args.model]["default_repo"]
    model, predict = load_model(args.model, repo, weights_path(args.model, repo), args.device)
    # before the check, so the check also shows that it does not change the scores
    prepare_for_gradients(model, args.model)
    if args.check_stft:
        return 0 if check_stft(model, predict, args.model, recordings, args) else 1
    if args.check_path:
        return 0 if check_path(model, args.model, recordings, args) else 1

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
