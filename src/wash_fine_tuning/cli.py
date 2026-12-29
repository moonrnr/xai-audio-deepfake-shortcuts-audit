from pathlib import Path

from main_study_explainer import __version__ as explainer_version
from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_runner.recordings.select_recordings import select_recordings
from main_study_scorer.audio.read_audio import read_audio
from main_study_scorer.models.aasist.predict_aasist import predict_aasist
from main_study_scorer.models.device_info import device_info
from main_study_scorer.models.set_determinism import set_determinism
from main_study_scorer.processing.check_determinism import check_determinism
from main_study_scorer.provenance.git_commit import git_commit
from wash_fine_tuning import __version__
from wash_fine_tuning.config import (
    DATASET,
    EXPLAINER_MODEL,
    MODELS,
    MODES,
    REPO_COMMIT,
    TIMES_PER_LABEL,
)
from wash_fine_tuning.inputs.missing_files import missing_files
from wash_fine_tuning.inputs.read_list_d import read_list_d
from wash_fine_tuning.inputs.read_random_recordings import read_random_recordings
from wash_fine_tuning.maps.maps_part import maps_part
from wash_fine_tuning.model.load_aasist_model import load_aasist_model
from wash_fine_tuning.output.format_summary import format_summary
from wash_fine_tuning.output.stage_1_paths import stage_1_paths
from wash_fine_tuning.parse_arguments import PROGRAM, parse_arguments
from wash_fine_tuning.scores.scores_part import scores_part
from wash_fine_tuning.times.times_part import times_part
from xai_audio_deepfake_shortcuts_audit.utils.find_repo_root import find_repo_root


def main(argv: list[str] | None = None) -> int:
    """Command line of Stage 1: check the files, load the model once, check that the same input
    gives the same score twice, run the chosen parts and print a summary.

    torch and captum are imported only inside the functions that need them, so --help works
    without them.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: Exit code: 0 if every part is complete without an error, 1 otherwise (argparse
        exits with 2 on wrong arguments).
    """
    args = parse_arguments(argv)
    model_config = MODELS[args.model]
    repo = Path(args.model_repo)

    # checks without torch, so a missing file stops the program before the model is loaded
    try:
        cwd = Path.cwd()
        if find_repo_root(cwd) != cwd:
            raise ValueError(f"run it from the project folder, not from {cwd}")
        list_d = read_list_d(args.list_d)
        # the random recordings of 15a are a part of list D, so the files of list D cover them
        random_recordings = read_random_recordings(args.random_list)
        missing = missing_files(args.audio_dir, list(list_d["file_id"]), repo, model_config)
        if missing:
            listed = "\n  ".join(str(path) for path in missing[:10])
            raise FileNotFoundError(f"{len(missing)} files are missing, e.g.:\n  {listed}")
        commit = git_commit(repo)
        if commit != REPO_COMMIT:
            raise ValueError(f"{repo} is at {commit}, expected {REPO_COMMIT} without local changes")
    except (OSError, ValueError) as error:
        print(f"{PROGRAM}: error: {error}", flush=True)
        return 1
    # the first --limit recordings per label in the order of the list (all with None)
    map_list = list_d if model_config["map_recordings"] == "list_d" else random_recordings
    times_list = select_recordings(random_recordings, [DATASET], TIMES_PER_LABEL)
    recordings = {
        "scores": select_recordings(list_d, [DATASET], args.limit),
        "maps": select_recordings(map_list, [DATASET], args.limit),
        "times": select_recordings(times_list, [DATASET], args.limit),
    }
    print(
        f"{PROGRAM} {__version__}: {args.model}, parts {' '.join(args.parts)}, limit {args.limit}; "
        f"list D {len(list_d)} recordings, all files there; repo {repo} at {commit}",
        flush=True,
    )

    # torch is imported only from here on (inside the functions that need it)
    try:
        set_determinism()
        info = device_info(args.device)
        model = load_aasist_model(repo, model_config, args.device)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        channels = model.encoder[5][0].conv2.out_channels
        print(
            f"{args.model} loaded: {repo / model_config['config']}, weights SHA-256 "
            f"{model_config['weights_sha256']} (checked), {parameters:,} parameters, encoder.5 "
            f"with {channels} channels; torch {info['torch_version']}, CUDA "
            f"{info['cuda_version']}, cuDNN {info['cudnn_version']}, {info['device']}",
            flush=True,
        )
        first_id = list_d["file_id"].iloc[0]
        first = read_audio(audio_file_path(args.audio_dir, DATASET, first_id, "identity"))
        scores = check_determinism(
            model, predict_aasist, first, MODES, EXPLAINER_MODEL, args.device
        )
        print(
            f"determinism check: ok ({first_id}, the same two scores per mode: {scores})",
            flush=True,
        )
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"{PROGRAM}: error: {error}", flush=True)
        return 1

    paths = stage_1_paths(args.output_dir, args.raw_dir, args.model)
    summaries = []
    if "scores" in args.parts:
        summaries.append(
            scores_part(
                model,
                args.model,
                recordings["scores"],
                args.audio_dir,
                paths["scores"],
                args.device,
            )
        )
    if "maps" in args.parts:
        # imported only here: captum is needed only where the maps are computed
        import captum

        run_info = {
            "explainer_version": explainer_version,
            "torch_version": info["torch_version"],
            "captum_version": captum.__version__,
            "device": info["device"],
        }
        summaries.append(
            maps_part(
                recordings["maps"], model, args.model, paths, args.audio_dir, args.device, run_info
            )
        )
    if "times" in args.parts:
        summaries.append(
            times_part(
                recordings["times"],
                model,
                args.model,
                args.audio_dir,
                paths["times"],
                args.device,
                info["device"],
            )
        )
    print(format_summary(args.model, summaries), flush=True)
    complete = all(s["ready"] == s["expected"] and not s["errors"] for s in summaries)
    return 0 if complete else 1
