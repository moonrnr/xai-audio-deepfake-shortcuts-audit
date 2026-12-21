import importlib.util
import os
from pathlib import Path


def load_wav2vec(repo: str | Path, weights: str | Path, device: str):
    """Build wav2vec 2.0 + AASIST from the authors' repository and load fine-tuned weights (LA
    or DF), as main_SSL_LA.py l. 240-249 and main_SSL_DF.py l. 238-247 do.

    - model.py of the authors (repository root), imported under the name "ssl_model"; it
      imports fairseq (on the pod the bundled copy, installed in editable mode);
    - Model(None, device): the args are not used by Model (model.py l. 433-504);
    - the current folder is the repository while the model is built, because model.py l. 24
      loads 'xlsr2_300m.pt' (XLS-R 300M) from the current folder; it is always switched back,
      also on an error; nothing else of the authors' code depends on the current folder (the
      prediction reads no file);
    - moved to the device right after it is built: extract_feat (model.py l. 34-37) switches
      the wav2vec 2.0 part to training mode if it is on another device than the input;
    - the fine-tuned weights replace all weights, also those of XLS-R; loaded with
      weights_only=True (the default of torch 2.9 used by the smoke test) and strict=True; a
      "module." prefix (training with nn.DataParallel, main_SSL_DF.py l. 240) is removed only
      if every key has it;
    - evaluation mode (dropout off), as produce_evaluation_file (main_SSL_LA.py l. 47).

    :param repo: Folder with the cloned SSL_Anti-spoofing repository (with xlsr2_300m.pt).
    :param weights: Fine-tuned weights file (LA_model.pth or Best_LA_model_for_DF.pth).
    :param device: "cuda" or "cpu".
    :returns: The model (torch.nn.Module) on device in evaluation mode.
    """
    # imported only here: torch (and fairseq, imported by model.py) only where a model is loaded
    import torch

    repo = Path(repo)
    spec = importlib.util.spec_from_file_location("ssl_model", repo / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        model = module.Model(None, device)
    finally:
        os.chdir(cwd)
    model = model.to(device)
    # weights_only=True: the file is read as tensors only, no other Python objects
    state = torch.load(weights, map_location=device, weights_only=True)
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module.") :]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()
