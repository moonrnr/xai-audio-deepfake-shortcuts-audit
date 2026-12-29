from pathlib import Path

from main_study_explainer.background.make_background import make_background
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_explainer.spectrogram.compute_stft import compute_stft
from main_study_explainer.torch_model.make_forward import make_forward
from main_study_explainer.torch_model.stft_tensor import stft_tensor
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio
from wash_fine_tuning.config import EXPLAINER_MODEL, GRID, MAP_MODE, MAP_VERSION


def recording_context(
    model, dataset: str, file_id: str, audio_dir: str | Path, device: str, with_noise: bool
) -> dict:
    """Values of one recording that compute_map of the explainer needs, made as in its
    explain_recording: the recording with silence (identity) in mode original, its STFT tensor,
    the backgrounds, the forward function and the grid main.

    :param model: The loaded model.
    :param dataset: Dataset of the recording (its folder in audio_dir).
    :param file_id: The recording.
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param device: "cuda" or "cpu".
    :param with_noise: Also the noise background (IG and feature ablation), not only zeros.
    :returns: {"model", "model_name" (always "aasist", config.EXPLAINER_MODEL), "grid",
        "inputs", "baselines", "forward", "input_samples", "ig_steps" (None; set per map),
        "score_recording" (score of the input after the STFT and back), "score_background"
        (background -> score of the background)}.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    waveform = read_audio(audio_file_path(audio_dir, dataset, file_id, MAP_VERSION))
    model_input = prepare_input(waveform, MAP_MODE, EXPLAINER_MODEL)
    inputs = stft_tensor(compute_stft(model_input), device)
    baselines = {"zeros": None}
    if with_noise:
        noise = make_background(waveform, MAP_MODE, EXPLAINER_MODEL, "noise")
        baselines["noise"] = stft_tensor(compute_stft(noise), device)
    forward = make_forward(model, EXPLAINER_MODEL, len(model_input))
    with torch.no_grad():
        score_recording = float(forward(inputs)[0])
        score_background = {
            name: float(forward(torch.zeros_like(inputs) if tensor is None else tensor)[0])
            for name, tensor in baselines.items()
        }
    return {
        "model": model,
        "model_name": EXPLAINER_MODEL,
        "grid": make_grid(len(model_input), EXPLAINER_MODEL, GRID),
        "inputs": inputs,
        "baselines": baselines,
        "forward": forward,
        "input_samples": len(model_input),
        "ig_steps": None,
        "score_recording": score_recording,
        "score_background": score_background,
    }
