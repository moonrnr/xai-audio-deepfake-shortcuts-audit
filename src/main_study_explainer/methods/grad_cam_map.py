import numpy as np


def grad_cam_map(forward, inputs, layer) -> np.ndarray:
    """Grad-CAM with captum.attr.LayerGradCam (defaults: plus and minus kept, no ReLU, sum over
    the channels).

    captum averages the gradient over all dimensions after dimension 1 and sums gradient x
    output over dimension 1, so dimension 1 of the layer output must be the channels (true for
    every layer in config.GRAD_CAM_LAYERS). No background.

    :param forward: Forward function (make_forward).
    :param inputs: STFT tensor (1, 257, frames, 2).
    :param layer: The layer (model.get_submodule(name)).
    :returns: Raw map without the batch and channel dimension, e.g. (23, 29) for AASIST,
        (29,) for RawNet2.
    """
    # imported only here: captum is needed only where a model runs
    from captum.attr import LayerGradCam

    attribution = LayerGradCam(forward, layer).attribute(inputs)
    return attribution[0, 0].detach().cpu().double().numpy()
