from main_study_explainer.config import MODELS


def model_score(model, model_name: str, batch):
    """Explained score of a batch of model inputs, with the graph kept for the gradients (the
    scorer's predict functions use no_grad and .item(), so they cannot be used here; their
    output formats are the same).

    - aasist: model returns (embedding, logits [spoof, bona fide]) -> logit 1 - logit 0;
    - rawnet2: log-probabilities [spoof, bona fide] -> 1 - 0 (equals the difference of logits);
    - wav2vec_la / wav2vec_df: logits [spoof, bona fide] -> 1 - 0; the input must be float32 on
      the device of the wav2vec 2.0 part, or the authors' extract_feat (model.py l. 34-37) would
      switch it to training mode; after the run it must still be in evaluation mode;
    - sonics_5s / sonics_120s: one logit "fake" of shape (n, 1) -> column 0.

    :param model: Loaded model (main_study_scorer load_model), evaluation mode.
    :param model_name: Key of config.MODELS.
    :param batch: torch.Tensor of shape (n, samples), float32, on the device of the model.
    :returns: torch.Tensor of shape (n,).
    :raises RuntimeError: If the wav2vec 2.0 part would switch or has switched to training mode,
        or the SONICS output is not one logit per input.
    """
    if model_name in ("wav2vec_la", "wav2vec_df"):
        parameter = next(model.ssl_model.model.parameters())
        if batch.device != parameter.device or batch.dtype != parameter.dtype:
            raise RuntimeError("extract_feat would switch the wav2vec 2.0 part to training mode")
        logits = model(batch)
        if model.ssl_model.model.training:
            raise RuntimeError("the wav2vec 2.0 part is in training mode (model.py l. 34-37)")
        return logits[:, 1] - logits[:, 0]
    if MODELS[model_name].get("input") == "sonics":
        logits = model(batch)
        if tuple(logits.shape) != (batch.shape[0], 1):
            raise RuntimeError(f"expected one logit per input, got {tuple(logits.shape)}")
        return logits[:, 0]
    output = model(batch)
    if model_name == "aasist":
        output = output[1]
    return output[:, 1] - output[:, 0]
