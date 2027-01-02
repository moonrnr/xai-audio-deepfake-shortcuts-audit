from pathlib import Path


def load_saved_weights(model, path: str | Path, device: str) -> dict:
    """Puts the weights of a saved epoch of the training program (epoch_<k>.pt) into the model
    built by load_aasist_model; strict (every key must match); evaluation mode.

    :param model: The model of load_aasist_model.
    :param path: The saved epoch (keys model, epoch, version, settings).
    :param device: "cuda" or "cpu".
    :returns: {"epoch", "strength", "batchnorm", "version"} of the file.
    """
    # imported only here: torch is needed only where a model is loaded
    import torch

    state = torch.load(Path(path), map_location=device, weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return {
        "epoch": state["epoch"],
        "strength": state["settings"]["strength"],
        "batchnorm": state["settings"]["batchnorm"],
        "version": state["version"],
    }
