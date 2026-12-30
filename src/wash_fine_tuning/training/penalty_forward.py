from main_study_explainer.config import GRAD_CAM_LAYERS
from wash_fine_tuning.config import EXPLAINER_MODEL
from wash_fine_tuning.training.map_silence_share import map_silence_share


def penalty_forward(model, inputs, matrices: dict, silent) -> dict:
    """One forward pass of a batch: the logits and the silence share of the Grad-CAM map of every
    recording, with the gradient kept, so that the penalty can correct the weights of the model.

    Grad-CAM as captum.attr.LayerGradCam in the explainer (Stages 2 and 3): score = logit bona
    fide - logit spoof; the gradient of the score at the output of encoder.5 is averaged over its
    frequency and time cells and multiplied with the output, summed over the channels; plus and
    minus kept, no ReLU. The gradient is computed with create_graph=True, so the map and its share
    are part of the graph. The input goes directly into the model (not through the STFT and back as
    in the explainer), so the maps differ very little from the maps of the explainer.

    The mode of the model is not changed: the caller sets it (in the training: Dropout on,
    BatchNorm as decided in section 8.4 of the plan). In a mode where the recordings of a batch do
    not depend on each other (Dropout and BatchNorm per recording or with stored values), the
    map of every recording is its own map.

    :param model: AASIST-L (load_aasist_model).
    :param inputs: torch.Tensor (recordings, 64600), float32, on the device of the model.
    :param matrices: grid_matrices (numpy), made once (penalty_matrices).
    :param silent: silent_columns of the recordings, numpy (recordings, grid columns).
    :returns: {"logits": (recordings, 2) [spoof, bona fide], "scores": (recordings,), "maps":
        the maps on the grid (recordings, rows, columns, empty cells 0), "shares": (recordings,)
        from 0 to 1, "empty": True for a map without importance (share 0)}, torch tensors (the
        maps and shares with their gradient).
    """
    # imported only here: torch is needed only where a model runs
    import torch

    layer = model.get_submodule(GRAD_CAM_LAYERS[EXPLAINER_MODEL]["grad_cam"])
    outputs = {}
    handle = layer.register_forward_hook(lambda module, args, output: outputs.update(layer=output))
    try:
        _, logits = model(inputs)
    finally:
        handle.remove()
    activations = outputs["layer"]
    scores = logits[:, 1] - logits[:, 0]
    # the recordings do not depend on each other, so the gradient of the sum is the gradient of
    # every score at its own activations
    (gradients,) = torch.autograd.grad(scores.sum(), activations, create_graph=True)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    coarse = (weights * activations).sum(dim=1)

    def tensor(values):
        return torch.as_tensor(values, dtype=coarse.dtype, device=coarse.device)

    result = map_silence_share(
        coarse, {name: tensor(values) for name, values in matrices.items()}, tensor(silent)
    )
    return {"logits": logits, "scores": scores, **result}
