from contextlib import AbstractContextManager, nullcontext


def gradient_context(model_name: str) -> AbstractContextManager:
    """Settings for the methods with gradients (IG, Grad-CAM).

    RawNet2 has a GRU, and cuDNN has no backward of a GRU in evaluation mode, so cuDNN is
    switched off while the gradient is computed; the model stays in evaluation mode.
    torch.backends.cudnn.flags sets all its flags (its defaults would also change deterministic,
    benchmark and allow_tf32), so the current values are passed and only enabled changes.

    :param model_name: Key of config.MODELS.
    :returns: A context manager: cuDNN off for rawnet2, nothing for the other models.
    """
    if model_name != "rawnet2":
        return nullcontext()
    # imported only here: torch is needed only where a model runs
    import torch

    cudnn = torch.backends.cudnn
    return cudnn.flags(
        enabled=False,
        benchmark=cudnn.benchmark,
        deterministic=cudnn.deterministic,
        allow_tf32=cudnn.allow_tf32,
        fp32_precision=None,
    )
