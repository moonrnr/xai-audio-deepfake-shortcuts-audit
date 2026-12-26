import numpy as np

from main_study_explainer.config import CHECK_TOLERANCE
from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_explainer.scores.explained_from_scorer import explained_from_scorer
from main_study_explainer.scores.scorer_score import scorer_score
from main_study_explainer.spectrogram.compute_stft import compute_stft
from main_study_explainer.torch_model.make_forward import make_forward
from main_study_explainer.torch_model.stft_tensor import stft_tensor
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio


def check_scores_row(recording, model, predict, model_name: str, args) -> dict:
    """Three scores of one recording, which must be the same up to the last digits:

    - scorer: from the scorer's CSV (the run of --variant, same mode); empty if it is missing;
    - plain: the plain model input with the scorer's predict function;
    - stft: after STFT and back (compute_stft, then the common forward function with
      torch.istft), as the methods see the input.

    :param recording: Row of recordings_for_model.
    :param model: Loaded model.
    :param predict: The scorer's predict function of the model (load_model).
    :param model_name: Key of config.MODELS.
    :param args: Command line arguments (audio_dir, variant, mode, device, scores_dir).
    :returns: Row with file_id, label, the three scores, their differences and ok (every
        difference <= CHECK_TOLERANCE and the same decision = same sign).
    """
    # imported only here: torch is needed only where a model runs
    import torch

    path = audio_file_path(args.audio_dir, recording.dataset, recording.file_id, args.variant)
    waveform = read_audio(path)
    model_input = prepare_input(waveform, args.mode, model_name)
    scorer = scorer_score(
        args.scores_dir, model_name, recording.dataset, args.mode, recording.file_id, args.variant
    )
    plain = explained_from_scorer(*predict(model, model_input, args.device))
    forward = make_forward(model, model_name, len(model_input))
    with torch.no_grad():
        stft = float(forward(stft_tensor(compute_stft(model_input), args.device))[0])
    scores = [score for score in (scorer, plain, stft) if score is not None]
    differences = {
        "plain_minus_scorer": None if scorer is None else plain - scorer,
        "stft_minus_plain": stft - plain,
        "stft_minus_scorer": None if scorer is None else stft - scorer,
    }
    small = all(
        abs(value) <= CHECK_TOLERANCE for value in differences.values() if value is not None
    )
    same_decision = len({bool(score > 0) for score in scores}) == 1
    return {
        "dataset": recording.dataset,
        "file_id": recording.file_id,
        "label": recording.label,
        "scorer": np.nan if scorer is None else scorer,
        "plain": plain,
        "stft": stft,
        **{name: np.nan if value is None else value for name, value in differences.items()},
        "ok": small and same_decision,
    }
