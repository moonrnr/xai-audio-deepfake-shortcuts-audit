def device_info(device: str) -> dict[str, str]:
    """Versions and device written into the log row of every dataset, because the same input
    can give scores that differ in the last digits on another GPU or with another torch / CUDA /
    cuDNN version.

    :param device: "cuda" or "cpu".
    :returns: {"torch_version", "cuda_version", "cudnn_version", "device"}; the device is the
        GPU name or "cpu"; an empty text where a version is not available.
    :raises RuntimeError: If device is "cuda" and no GPU is available.
    """
    # imported only here: torch is needed only where a model is loaded
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda, but no GPU is available")
    cudnn_version = torch.backends.cudnn.version() if device == "cuda" else None
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
        "cudnn_version": "" if cudnn_version is None else str(cudnn_version),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }
