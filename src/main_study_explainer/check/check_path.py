from pathlib import Path

import pandas as pd

from main_study_explainer.background.make_background import make_background
from main_study_explainer.config import BACKGROUNDS, CHECK_PATH_NAME, MODELS, PATH_ALPHAS
from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_explainer.spectrogram.compute_stft import compute_stft
from main_study_explainer.torch_model.make_forward import make_forward
from main_study_explainer.torch_model.stft_tensor import stft_tensor
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio


def check_path(model, model_name: str, recordings: pd.DataFrame, args) -> bool:
    """--check-path: the score along the path of Integrated Gradients, background + a *
    (recording - background) for every a in config.PATH_ALPHAS, both backgrounds.

    With zeros this is a quieter copy of the recording (a = 0.1: 20 dB quieter). The same
    backgrounds (make_background) and forward function (make_forward) as the methods; a = 0 gives
    score_background and a = 1 score_recording of the log. Only numbers, no OK / problem. Prints
    the table (one row per recording and background, one column per a) and saves it as CSV in
    the folder of the model (one row per recording, background and a).

    :param model: Loaded model.
    :param model_name: Key of config.MODELS.
    :param recordings: Recordings of the model (recordings_for_model).
    :param args: Command line arguments (audio_dir, variant, mode, device, output_dir).
    :returns: True if every recording was computed, False if one had an error.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    rows = []
    ok = True
    for recording in recordings.itertuples():
        try:
            path = audio_file_path(
                args.audio_dir, recording.dataset, recording.file_id, args.variant
            )
            waveform = read_audio(path)
            model_input = prepare_input(waveform, args.mode, model_name)
            inputs = stft_tensor(compute_stft(model_input), args.device)
            forward = make_forward(model, model_name, len(model_input))
            for background in BACKGROUNDS:
                if background == "zeros":
                    baseline = torch.zeros_like(inputs)
                else:
                    noise = make_background(waveform, args.mode, model_name, background)
                    baseline = stft_tensor(compute_stft(noise), args.device)
                for alpha in PATH_ALPHAS:
                    with torch.no_grad():
                        score = forward(baseline + alpha * (inputs - baseline))[0]
                    rows.append(
                        {
                            "dataset": recording.dataset,
                            "file_id": recording.file_id,
                            "label": recording.label,
                            "background": background,
                            "alpha": alpha,
                            "score": float(score),
                        }
                    )
        except Exception as error:
            print(f"{recording.file_id}: error {type(error).__name__}: {error}", flush=True)
            ok = False
    table = pd.DataFrame(rows)
    if not table.empty:
        wide = table.pivot_table(
            index=["file_id", "label", "background"], columns="alpha", values="score", sort=False
        )
        print(wide.to_string(), flush=True)
        folder = Path(args.output_dir) / MODELS[model_name]["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(folder / CHECK_PATH_NAME.format(model=model_name, mode=args.mode), index=False)
    return ok
