import importlib.util
from pathlib import Path

from main_study_scorer.config import MODELS


def load_rawnet2(repo: str | Path, weights: str | Path, device: str):
    """Build RawNet2 (ASVspoof 2021 DF baseline) from its repository and load the pretrained
    weights, as the authors' DF/Baseline-RawNet2/main.py does (l. 147-150, 184, 192).

    The model code (model.py) and its config (model_config_RawNet.yaml, key "model") come from
    <repo>/DF/Baseline-RawNet2/ (symlinks to LA/Baseline-RawNet2/), so the model is exactly the
    authors'. The config is read with yaml.safe_load (the authors' yaml.load without a Loader
    fails in PyYAML 6; same result for this file). The weights are loaded strictly, without
    removing a "module." prefix (main.py l. 192), and the model is put in evaluation mode.

    :param repo: Folder with the cloned asvspoof-challenge/2021 repository.
    :param weights: Weights file (weights_path), pre_trained_DF_RawNet2.pth.
    :param device: "cuda" or "cpu".
    :returns: The model (torch.nn.Module) on device in evaluation mode.
    """
    # imported only here: torch (and PyYAML) are needed only where a model is loaded
    import torch
    import yaml

    code_dir = Path(repo) / MODELS["rawnet2"]["code_dir"]
    spec = importlib.util.spec_from_file_location("rawnet2_model", code_dir / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with open(code_dir / "model_config_RawNet.yaml") as file:
        config = yaml.safe_load(file)["model"]
    model = module.RawNet(config, device).to(device)
    # weights_only=True: the file is read as tensors only, no other Python objects
    state = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
