import importlib.util
import json
from pathlib import Path

from main_study_scorer.provenance.sha256_file import sha256_file


def load_aasist_model(repo: str | Path, model_config: dict, device: str):
    """Build AASIST or AASIST-L with the authors' code and load the authors' weights.

    The SHA-256 of the weights is checked first. The model code (models/AASIST.py) and its
    config (model_config["config"], key "model_config") come from the authors' repository. The
    weights are loaded strictly (every key must match) and the model is put in evaluation mode
    (dropout off, BatchNorm with its stored statistics).

    :param repo: Folder of the authors' repository.
    :param model_config: config.MODELS[model] (config, weights, weights_sha256).
    :param device: "cuda" or "cpu".
    :returns: The model (torch.nn.Module) on device in evaluation mode.
    :raises ValueError: If the SHA-256 of the weights is not the expected one.
    """
    repo = Path(repo)
    weights = repo / model_config["weights"]
    weights_sha256 = sha256_file(weights)
    if weights_sha256 != model_config["weights_sha256"]:
        raise ValueError(
            f"SHA-256 of {weights} is {weights_sha256}, expected {model_config['weights_sha256']}"
        )
    # imported only here: torch is needed only where a model is loaded
    import torch

    spec = importlib.util.spec_from_file_location("aasist_model", repo / "models" / "AASIST.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with open(repo / model_config["config"]) as file:
        config = json.load(file)["model_config"]
    model = module.Model(config).to(device)
    # weights_only=True: the file is read as tensors only, no other Python objects
    state = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
