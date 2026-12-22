from pathlib import Path

from main_study_scorer.config import MODELS


def weights_path(model: str, repo: str | Path, override: str | Path | None = None) -> Path:
    """Path of the weights file of a model.

    Only the path is chosen here; the SHA-256 of the file is always checked against the value of
    config.MODELS, also for a path given with --weights.

    :param model: Name of the model (key of config.MODELS).
    :param repo: Folder of the authors' repository of the model.
    :param override: Path given with --weights, or None.
    :returns: override if given; otherwise the "weights" of config.MODELS, inside repo if it is
        relative (e.g. AASIST: <repo>/models/weights/AASIST.pth) and as it is if absolute
        (e.g. RawNet2: /workspace/weights/rawnet2/unpacked/pre_trained_DF_RawNet2.pth).
    """
    if override is not None:
        return Path(override)
    weights = Path(MODELS[model]["weights"])
    return weights if weights.is_absolute() else Path(repo) / weights
