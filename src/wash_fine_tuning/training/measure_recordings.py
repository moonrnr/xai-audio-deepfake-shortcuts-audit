import numpy as np

from wash_fine_tuning.config import MEASURE_BATCH
from wash_fine_tuning.training.penalty_forward import penalty_forward


def measure_recordings(model, data: dict, matrices: dict, device: str) -> dict:
    """The values of every recording of the measurement, in evaluation mode (the mode of every
    module is put back afterwards).

    With silence: score and silence share of the Grad-CAM map in one pass (penalty_forward; the
    gradient of the map is taken with autograd.grad, which does not touch the .grad of the
    weights). Without silence (trim_both): only the score, without a gradient. Dropout is off, so
    nothing random is used and the training is not changed.

    :param model: AASIST-L.
    :param data: measurement_data: "with" and "without" (inputs, float32 (recordings, samples)),
        "silent" (silent columns of the recordings with silence).
    :param matrices: grid_matrices of the penalty.
    :param device: "cuda" or "cpu".
    :returns: {"score_with", "silence_share", "empty", "score_without"}: numpy arrays, one value
        per recording.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    modes = {module: module.training for module in model.modules()}
    model.eval()
    parts = {"score_with": [], "silence_share": [], "empty": [], "score_without": []}
    try:
        for start in range(0, len(data["with"]), MEASURE_BATCH):
            rows = slice(start, start + MEASURE_BATCH)
            inputs = torch.as_tensor(data["with"][rows], device=device)
            result = penalty_forward(model, inputs, matrices, data["silent"][rows])
            parts["score_with"].append(result["scores"].detach().double().cpu().numpy())
            parts["silence_share"].append(result["shares"].detach().double().cpu().numpy())
            parts["empty"].append(result["empty"].cpu().numpy())
            with torch.no_grad():
                _, logits = model(torch.as_tensor(data["without"][rows], device=device))
            parts["score_without"].append((logits[:, 1] - logits[:, 0]).double().cpu().numpy())
    finally:
        for module, training in modes.items():
            module.training = training
    return {name: np.concatenate(values) for name, values in parts.items()}
