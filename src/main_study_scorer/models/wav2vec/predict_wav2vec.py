import numpy as np


def predict_wav2vec(model, model_input: np.ndarray, device: str) -> tuple[float, float]:
    """Run wav2vec 2.0 + AASIST once on one input (batch of one) and wait until the GPU has
    finished.

    Training-mode trap of the authors' code: extract_feat (model.py l. 34-37) moves the wav2vec
    2.0 part and switches it to training mode (dropout on) if the input has another device or
    dtype than that part. So the input is float32 and on the device of the model, checked
    before the model runs; after it runs, the wav2vec 2.0 part must still be in evaluation
    mode. Either check failing raises RuntimeError (the determinism check stops the program).

    :param model: The loaded model (load_wav2vec).
    :param model_input: 1-D float32 array (fit_length): 64,600 samples in mode "original", the
        whole recording in mode "full".
    :param device: "cuda" or "cpu".
    :returns: (score_bonafide, score_spoof): the raw logits (nn.Linear without softmax,
        model.py l. 504, 595-597) of class 1 (bona fide) and class 0 (spoof); the authors'
        score is class 1 (main_SSL_LA.py and main_SSL_DF.py l. 61; bona fide = 1,
        data_utils_SSL.py l. 29); higher score_bonafide = more likely real.
    """
    # imported only here: torch is needed only where a model is loaded
    import torch

    batch = torch.from_numpy(np.ascontiguousarray(model_input, dtype=np.float32))[None]
    batch = batch.to(device)
    # float32 on the device of the wav2vec 2.0 part, or extract_feat would switch it to training
    parameter = next(model.ssl_model.model.parameters())
    if batch.device != parameter.device or batch.dtype != parameter.dtype:
        raise RuntimeError(
            f"input {batch.dtype} on {batch.device}, wav2vec 2.0 part {parameter.dtype} on "
            f"{parameter.device}: extract_feat would switch it to training mode"
        )
    with torch.no_grad():
        logits = model(batch)  # [spoof, bona fide]
    if model.ssl_model.model.training:
        raise RuntimeError("the wav2vec 2.0 part is in training mode (model.py l. 34-37)")
    if device == "cuda":
        torch.cuda.synchronize()  # GPU work is asynchronous; wait until it is done
    return logits[0, 1].item(), logits[0, 0].item()
