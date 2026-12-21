from collections.abc import Callable

import numpy as np

from main_study_scorer.audio.prepare_input import prepare_input


def check_determinism(
    model,
    predict: Callable,
    waveform: np.ndarray,
    modes: list[str],
    model_name: str,
    device: str,
) -> dict[str, tuple[float | None, float]]:
    """Score one recording twice in every mode and check that both scores are exactly equal.

    :param model: The loaded model.
    :param predict: Its prediction function (load_model): predict(model, model_input, device)
        -> (score_bonafide, score_spoof); score_bonafide is None for SONICS (compared as
        well).
    :param waveform: Samples of the recording (read_audio).
    :param modes: Modes to check, e.g. ["original", "full"].
    :param model_name: Key of config.MODELS (prepare_input: the input of each model).
    :param device: "cuda" or "cpu".
    :returns: Mode -> (score_bonafide, score_spoof) of the first prediction.
    :raises RuntimeError: If the two predictions of a mode differ, even in the last digit.
    """
    scores = {}
    for mode in modes:
        model_input = prepare_input(waveform, mode, model_name)
        first = predict(model, model_input, device)
        second = predict(model, model_input, device)
        if first != second:
            raise RuntimeError(
                f"determinism check failed in mode {mode}: {first} != {second} for the same input"
            )
        scores[mode] = first
    return scores
