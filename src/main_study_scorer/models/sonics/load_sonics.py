import json
from pathlib import Path

from main_study_scorer.config import SAMPLE_RATE_HZ


def load_sonics(
    repo: str | Path,
    weights: str | Path,
    hf_config: str | Path,
    input_samples: int,
    device: str,
):
    """Build SONICS SpecTTTra-alpha from its config.json and load its weights, as the authors'
    HFAudioClassifier.from_pretrained does for a local folder (sonics/models/hf_model.py
    l. 31-44), with two differences: torch.load gets weights_only=True explicitly (from_pretrained
    leaves it to the torch default, which is True in torch 2.9), and the result of
    load_state_dict is printed.

    - the code is the installed package `sonics` (editable install of the repository on the
      pod); it must be imported from repo, so the git commit checked by the scorer is the code
      that runs;
    - HFAudioClassifier(config): the model, its mel spectrogram (torchaudio) and the SpecTTTra
      encoder are built from config.json (dict2cfg, sonics/utils/config.py l. 4-13);
    - the input length and the sample rate of the config must be the scorer's: input_samples
      (max_len = max_time * sample_rate) and 16 kHz;
    - load_state_dict(strict=False) as the authors (hf_model.py l. 18, 43): a key that does not
      fit gives no error, so missing_keys and unexpected_keys are printed (on the pod both were
      empty for both checkpoints);
    - moved to the device, evaluation mode (dropout off, no augmentation: model.py l. 102).

    :param repo: Folder with the cloned sonics repository (installed in editable mode).
    :param weights: pytorch_model.bin of the checkpoint.
    :param hf_config: config.json of the checkpoint.
    :param input_samples: Expected max_len of the config (config.MODELS).
    :param device: "cuda" or "cpu".
    :returns: The model (torch.nn.Module) on device in evaluation mode.
    :raises ImportError: If the package sonics is not installed or not imported from repo.
    :raises ValueError: If max_len or the sample rate of the config is not the expected one.
    """
    # imported only here: torch (and sonics, which imports torchaudio and timm) only where a
    # model is loaded
    import sonics
    import torch
    from sonics import HFAudioClassifier

    package = Path(sonics.__file__).resolve()
    if not package.is_relative_to(Path(repo).resolve()):
        raise ImportError(
            f"the package sonics is imported from {package.parent}, not from {repo} (the "
            "repository whose commit is checked); install it with `uv pip install -e` from there"
        )

    with open(hf_config, encoding="utf-8") as file:
        model = HFAudioClassifier(json.load(file))
    audio = model.config.audio
    if audio.max_len != input_samples or audio.sample_rate != SAMPLE_RATE_HZ:
        raise ValueError(
            f"{hf_config}: max_len {audio.max_len} at {audio.sample_rate} Hz, the scorer expects "
            f"{input_samples} at {SAMPLE_RATE_HZ} Hz"
        )

    state = torch.load(weights, map_location="cpu", weights_only=True)
    result = model.load_state_dict(state, strict=False)
    print(
        f"load_state_dict(strict=False): missing_keys {result.missing_keys}, "
        f"unexpected_keys {result.unexpected_keys}",
        flush=True,
    )
    model.to(device)
    return model.eval()
