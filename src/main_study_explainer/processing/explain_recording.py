from datetime import datetime, timezone
from pathlib import Path

from main_study_explainer.background.make_background import make_background
from main_study_explainer.config import LOG_NAME, MODELS
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_explainer.output.append_explainer_log_row import append_explainer_log_row
from main_study_explainer.output.map_path import map_path
from main_study_explainer.processing.map_jobs import map_jobs
from main_study_explainer.processing.run_map import run_map
from main_study_explainer.spectrogram.compute_stft import compute_stft
from main_study_explainer.torch_model.make_forward import make_forward
from main_study_explainer.torch_model.stft_tensor import stft_tensor
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio


def explain_recording(recording, model, model_name: str, args, run_info: dict) -> int:
    """All maps of one recording (map_jobs): occlusion, IG and feature ablation once per
    background, Grad-CAM once (no background; SONICS: two maps). Maps whose file exists are
    skipped.

    :param recording: Row of recordings_for_model (dataset, file_id, label).
    :param model: Loaded model (prepare_for_gradients already applied).
    :param model_name: Key of config.MODELS.
    :param args: Command line arguments (methods, backgrounds, ig_steps, grid, mode, audio_dir,
        output_dir, device, save_raw, variant).
    :param run_info: explainer_version, torch_version, captum_version, device for the log.
    :returns: Number of errors.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    jobs = map_jobs(args.methods, args.backgrounds, model_name, args.ig_steps)
    paths = {
        job: map_path(
            args.output_dir,
            model_name,
            job[1],
            job[2],
            args.grid,
            args.mode,
            recording.file_id,
            ".csv",
        )
        for job in jobs
    }
    todo = [job for job in jobs if not paths[job].is_file()]
    print(
        f"{recording.dataset} {recording.file_id}: {len(todo)} maps to do, "
        f"{len(jobs) - len(todo)} already there",
        flush=True,
    )
    if not todo:
        return 0

    log_path = (
        Path(args.output_dir) / MODELS[model_name]["folder"] / LOG_NAME.format(model=model_name)
    )
    base_row = {
        **run_info,
        "model": model_name,
        "dataset": recording.dataset,
        "file_id": recording.file_id,
        "label": recording.label,
        "mode": args.mode,
        "grid": args.grid,
    }
    try:
        audio_path = audio_file_path(
            args.audio_dir, recording.dataset, recording.file_id, args.variant
        )
        waveform = read_audio(audio_path)
        model_input = prepare_input(waveform, args.mode, model_name)
        inputs = stft_tensor(compute_stft(model_input), args.device)
        baselines = {"zeros": None}
        if any(job[2] == "noise" for job in todo):
            noise = make_background(waveform, args.mode, model_name, "noise")
            baselines["noise"] = stft_tensor(compute_stft(noise), args.device)
        forward = make_forward(model, model_name, len(model_input))
        with torch.no_grad():
            score_recording = float(forward(inputs)[0])
            score_background = {
                name: float(forward(torch.zeros_like(inputs) if tensor is None else tensor)[0])
                for name, tensor in baselines.items()
            }
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        append_explainer_log_row(
            log_path,
            {
                **base_row,
                "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "method": "setup",
                "status": "error",
                "error": message,
            },
        )
        print(f"   setup: error {message}", flush=True)
        return 1

    context = {
        "model": model,
        "model_name": model_name,
        "file_id": recording.file_id,
        "grid": make_grid(len(model_input), model_name, args.grid),
        "inputs": inputs,
        "baselines": baselines,
        "forward": forward,
        "input_samples": len(model_input),
        "ig_steps": args.ig_steps,
        "score_recording": score_recording,
        "score_background": score_background,
        "base_row": base_row,
        "log_path": log_path,
    }
    return sum(not run_map(job, paths[job], context, args) for job in todo)
