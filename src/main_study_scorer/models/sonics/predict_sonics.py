import numpy as np


def predict_sonics(model, model_input: np.ndarray, device: str) -> tuple[None, float]:
    """Run SONICS once on one input (batch of one) and wait until the GPU has finished.

    - full float32, no autocast: the authors evaluate with mixed precision
      (environment.mixed_precision true; train.py l. 161-163), the scorer keeps float32 as for
      the other models; the mel spectrogram is float32 in both cases (autocast off,
      sonics/layers/feature.py l. 65-70);
    - the mel spectrogram is computed inside the model, on the device (feature.py l. 54-74);
    - attention uses timm's fused attention if timm chooses it (TIMM_FUSED_ATTN is not set);
      it can change the last digits, not the method; repeatability is checked by the
      determinism check at the start;
    - after the run every part of the model must still be in evaluation mode (augmentation and
      dropout only in training mode, model.py l. 102), and the output must be one logit.

    :param model: The loaded model (load_sonics).
    :param model_input: 1-D float32 array of max_len samples (prepare_input).
    :param device: "cuda" or "cpu".
    :returns: (score_bonafide, score_spoof) = (None, logit): one raw logit of class "fake"
        (num_classes 1; fake = 1, data_split.py l. 10-14; the authors apply a sigmoid and the
        threshold 0.5, train.py l. 171-177); higher = more likely AI-generated, the opposite
        direction to score_bonafide of the speech models; no score_bonafide.
    :raises RuntimeError: If a part of the model is in training mode or the output is not one
        logit.
    """
    # imported only here: torch is needed only where a model is loaded
    import torch

    batch = torch.from_numpy(np.ascontiguousarray(model_input, dtype=np.float32))[None]
    batch = batch.to(device)  # shape (1, max_len), float32, on the device of the model
    with torch.no_grad():
        logits = model(batch)
    if any(module.training for module in model.modules()):
        raise RuntimeError("a part of the SONICS model is in training mode")
    if tuple(logits.shape) != (1, 1):
        raise RuntimeError(f"expected one logit of shape (1, 1), got {tuple(logits.shape)}")
    if device == "cuda":
        torch.cuda.synchronize()  # GPU work is asynchronous; wait until it is done
    return None, logits[0, 0].item()
