def set_training_mode(model, batchnorm: str):
    """Mode of the model in a training step: Dropout on, as the authors; BatchNorm "stored" =
    its mean values of the authors are used and kept (BatchNorm in evaluation mode, its weights
    still learn), "updated" = they are computed again from every batch (training mode).

    :param model: AASIST-L.
    :param batchnorm: "stored" or "updated" (config.BATCHNORM_SETTINGS).
    :returns: The same model.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    model.train()
    if batchnorm == "stored":
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
    return model
