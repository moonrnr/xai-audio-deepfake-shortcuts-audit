def prepare_for_gradients(model, model_name: str) -> None:
    """Let the gradient reach the input of wav2vec 2.0 (nothing to do for the other models).

    fairseq wav2vec2.py l. 550-555: with feature_grad_mult 0 the feature extractor runs under
    torch.no_grad (no gradient at all), with another value than 1 its gradient is scaled
    (GradMultiply). With 1.0 neither happens; the forward values, so the scores, are the same.
    The old value is printed. The model stays in evaluation mode.

    :param model: Loaded model.
    :param model_name: Key of config.MODELS.
    """
    if model_name in ("wav2vec_la", "wav2vec_df"):
        wav2vec = model.ssl_model.model
        print(f"feature_grad_mult: {wav2vec.feature_grad_mult} -> 1.0", flush=True)
        wav2vec.feature_grad_mult = 1.0
