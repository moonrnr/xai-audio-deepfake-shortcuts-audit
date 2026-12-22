import numpy as np


def predict_rawnet2(model, model_input: np.ndarray, device: str) -> tuple[float, float]:
    """Run RawNet2 once on one input (batch of one) and wait until the GPU has finished.

    :param model: The loaded RawNet2 model (load_rawnet2).
    :param model_input: 1-D float32 array (fit_length): 64,600 samples in mode "original", the
        whole recording in mode "full".
    :param device: "cuda" or "cpu".
    :returns: (score_bonafide, score_spoof): the log-probabilities (output of LogSoftmax, so
        <= 0, not logits) of class 1 (bona fide) and class 0 (spoof), model.py l. 199, 258;
        the authors' score is class 1 (DF/Baseline-RawNet2/main.py l. 46-48); higher
        score_bonafide = more likely real.
    """
    # imported only here: torch is needed only where a model is loaded
    import torch

    batch = torch.from_numpy(np.ascontiguousarray(model_input, dtype=np.float32))[None]
    with torch.no_grad():
        log_probabilities = model(batch.to(device))  # RawNet2 returns [spoof, bona fide]
    if device == "cuda":
        torch.cuda.synchronize()  # GPU work is asynchronous; wait until it is done
    return log_probabilities[0, 1].item(), log_probabilities[0, 0].item()
