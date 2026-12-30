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
    BACKGROUNDS,
    EXPLAINER_MODEL,
    MAP_VERSION,
    MODEL,
    MODEL_NAME,
    MODES,
    REPO_COMMIT,
)
from wash_fine_tuning.inputs.missing_files import missing_files
from wash_fine_tuning.inputs.read_recordings import read_recordings
from wash_fine_tuning.maps.map_jobs import map_jobs
from wash_fine_tuning.maps.maps_part import maps_part
from wash_fine_tuning.model.load_aasist_model import load_aasist_model
from wash_fine_tuning.model.load_saved_weights import load_saved_weights
from wash_fine_tuning.model.weights_fingerprint import weights_fingerprint
from wash_fine_tuning.output.check_scores_file import check_scores_file
from wash_fine_tuning.output.check_weights_file import check_weights_file
from wash_fine_tuning.output.format_summary import format_summary
from wash_fine_tuning.output.result_paths import result_paths
from wash_fine_tuning.parse_arguments import PROGRAM, parse_arguments
from wash_fine_tuning.scores.scores_part import scores_part
from xai_audio_deepfake_shortcuts_audit.utils.find_repo_root import find_repo_root


def main(argv: list[str] | None = None) -> int:
    """Command line: check the files and that the output folder belongs to these weights, load
    the model once (with --weights a saved epoch into the model of the authors), check that the
    same input gives the same score twice, run the chosen parts for the recordings of the list
    and print a summary.

    torch and captum are imported only inside the functions that need them, so --help works
    without them.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: Exit code: 0 if every part is complete without an error, 1 otherwise (argparse
        exits with 2 on wrong arguments).
    """
    args = parse_arguments(argv)
    repo = Path(args.model_repo)
    # the files of the model: <output-dir>/<model>/<model>_scores.csv, ..._explainer_log.csv and
    # one folder per map; raw files in <raw-dir>/<model>/
    paths = result_paths(args.output_dir, args.raw_dir, MODEL_NAME)

    # checks without torch, so a missing file stops the program before the model is loaded
    try:
        cwd = Path.cwd()
        if find_repo_root(cwd) != cwd:
            raise ValueError(f"run it from the project folder, not from {cwd}")
        recordings = read_recordings(args.recordings)
        # --limit: the first N recordings per dataset and label, in the order of the list
        datasets = list(dict.fromkeys(recordings["dataset"]))
        recordings = select_recordings(recordings, datasets, args.limit)
        missing = missing_files(args.audio_dir, recordings, repo, MODEL)
        if missing:
            listed = "\n  ".join(str(path) for path in missing[:10])
            raise FileNotFoundError(f"{len(missing)} files are missing, e.g.:\n  {listed}")
        if "scores" in args.parts:
            check_scores_file(paths["scores"], recordings)
        commit = git_commit(repo)
        if commit != REPO_COMMIT:
            raise ValueError(f"{repo} is at {commit}, expected {REPO_COMMIT} without local changes")
        # the folder of the model belongs to one set of weights (maps that exist are skipped)
        fingerprint = weights_fingerprint(args.weights)
        check_weights_file(paths["scores"].parent, fingerprint)
    except (OSError, ValueError) as error:
        print(f"{PROGRAM}: error: {error}", flush=True)
        return 1
    print(
        f"{PROGRAM} {__version__}: {MODEL_NAME}, parts {' '.join(args.parts)}, maps "
        f"{' '.join(args.maps) or '-'}, limit {args.limit}; {len(recordings)} recordings of "
        f"{args.recordings} in {len(datasets)} datasets, all files there; repo {repo} at {commit}",
        flush=True,
    )
    if args.maps and args.backgrounds != BACKGROUNDS:
        print(f"backgrounds of ig and feature_ablation: {' '.join(args.backgrounds)}", flush=True)

    # torch is imported only from here on (inside the functions that need it)
    try:
        set_determinism()
        info = device_info(args.device)
        model = load_aasist_model(repo, MODEL, args.device)
        if args.weights is not None:
            saved = load_saved_weights(model, args.weights, args.device)
            print(
                f"saved weights loaded instead of the weights of the authors: {args.weights}, "
                f"strength {saved['strength']}, epoch {saved['epoch']}, BatchNorm "
                f"{saved['batchnorm']}, training version {saved['version']}, SHA-256 "
                f"{fingerprint['sha256']}",
                flush=True,
            )
        parameters = sum(parameter.numel() for parameter in model.parameters())
        channels = model.encoder[5][0].conv2.out_channels
        print(
            f"{MODEL_NAME} loaded: {repo / MODEL['config']}, weights SHA-256 "
            f"{MODEL['weights_sha256']} (checked), {parameters:,} parameters, encoder.5 "
            f"with {channels} channels; torch {info['torch_version']}, CUDA "
            f"{info['cuda_version']}, cuDNN {info['cudnn_version']}, {info['device']}",
            flush=True,
        )
        first = recordings.iloc[0]
        waveform = read_audio(
            audio_file_path(args.audio_dir, first["dataset"], first["file_id"], MAP_VERSION)
        )
        scores = check_determinism(
            model, predict_aasist, waveform, MODES, EXPLAINER_MODEL, args.device
        )
        print(
            f"determinism check: ok ({first['file_id']}, the same two scores per mode: {scores})",
            flush=True,
        )
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"{PROGRAM}: error: {error}", flush=True)
        return 1

    summaries = []
    if "scores" in args.parts:
        summaries.append(
            scores_part(model, MODEL_NAME, recordings, args.audio_dir, paths["scores"], args.device)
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
        jobs = map_jobs(args.maps, args.backgrounds)
        summaries.append(
            maps_part(
                recordings, jobs, model, MODEL_NAME, paths, args.audio_dir, args.device, run_info
            )
        )
    print(format_summary(MODEL_NAME, summaries), flush=True)
    complete = all(s["ready"] == s["expected"] and not s["errors"] for s in summaries)
    return 0 if complete else 1
