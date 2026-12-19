from collections.abc import Callable

import numpy as np

from main_study_scorer.audio.fit_length import fit_length


def check_determinism(
    model,
    predict: Callable,
    waveform: np.ndarray,
    modes: list[str],
    input_samples: int,
    device: str,
) -> dict[str, tuple[float, float]]:
    """Score one recording twice in every mode and check that both scores are exactly equal.

    :param model: The loaded model.
    :param predict: Its prediction function (load_model): predict(model, model_input, device)
        -> (score_bonafide, score_spoof).
    :param waveform: Samples of the recording (read_audio).
    :param modes: Modes to check, e.g. ["original", "full"].
    :param input_samples: Input length of mode "original".
    :param device: "cuda" or "cpu".
    :returns: Mode -> (score_bonafide, score_spoof) of the first prediction.
    :raises RuntimeError: If the two predictions of a mode differ, even in the last digit.
    """
    scores = {}
    for mode in modes:
        model_input = fit_length(waveform, mode, input_samples)
        first = predict(model, model_input, device)
        second = predict(model, model_input, device)
        if first != second:
            raise RuntimeError(
                f"determinism check failed in mode {mode}: {first} != {second} for the same input"
            )
        scores[mode] = first
    return scores
