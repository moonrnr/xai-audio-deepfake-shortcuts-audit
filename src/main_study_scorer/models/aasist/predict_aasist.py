import numpy as np


def predict_aasist(model, model_input: np.ndarray, device: str) -> tuple[float, float]:
    """Run AASIST once on one input (batch of one) and wait until the GPU has finished.

    :param model: The loaded AASIST model (load_aasist).
    :param model_input: 1-D float32 array (fit_length): 64,600 samples in mode "original", the
        whole recording in mode "full".
    :param device: "cuda" or "cpu".
    :returns: (score_bonafide, score_spoof): the raw logits of class 1 (bona fide) and class 0
        (spoof); higher score_bonafide = more likely real.
    """
    # imported only here: torch is needed only where a model is loaded
    import torch

    batch = torch.from_numpy(np.ascontiguousarray(model_input, dtype=np.float32))[None]
    with torch.no_grad():
        _, logits = model(batch.to(device))  # AASIST returns (embedding, logits [spoof, bona fide])
    if device == "cuda":
        torch.cuda.synchronize()  # GPU work is asynchronous; without this the time is too short
    return logits[0, 1].item(), logits[0, 0].item()
