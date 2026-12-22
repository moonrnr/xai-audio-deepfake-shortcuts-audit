import importlib.util
import json
from pathlib import Path


def load_aasist(repo: str | Path, weights: str | Path, device: str):
    """Build AASIST from its repository and load the pretrained weights.

    The model code (models/AASIST.py) and its config (config/AASIST.conf, "model_config") come
    from the authors' repository, so the model is exactly theirs. The weights are loaded
    strictly (every key must match) and the model is put in evaluation mode (dropout off,
    BatchNorm with its stored statistics).

    :param repo: Folder with the cloned AASIST repository.
    :param weights: Weights file (weights_path; default <repo>/models/weights/AASIST.pth).
    :param device: "cuda" or "cpu".
    :returns: The model (torch.nn.Module) on device in evaluation mode.
    """
    # imported only here: torch is needed only where a model is loaded
    import torch

    repo = Path(repo)
    spec = importlib.util.spec_from_file_location("aasist_model", repo / "models" / "AASIST.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with open(repo / "config" / "AASIST.conf") as file:
        config = json.load(file)["model_config"]
    model = module.Model(config).to(device)
    # weights_only=True: the file is read as tensors only, no other Python objects
    state = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
