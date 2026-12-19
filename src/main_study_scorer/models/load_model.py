from collections.abc import Callable
from pathlib import Path


def load_model(name: str, repo: str | Path, device: str) -> tuple[object, Callable]:
    """Load a model and return it with its prediction function.

    The loader of a model is imported only when that model is chosen, so a new model needs
    only its own files (models/<name>/load_<name>.py, predict_<name>.py), one entry in
    config.MODELS and one branch here.

    :param name: Key of config.MODELS, e.g. "aasist".
    :param repo: Folder with the authors' repository of the model.
    :param device: "cuda" or "cpu".
    :returns: (model, predict), where predict(model, model_input, device) returns
        (score_bonafide, score_spoof).
    :raises ValueError: If the model is unknown.
    """
    if name == "aasist":
        from main_study_scorer.models.aasist.load_aasist import load_aasist
        from main_study_scorer.models.aasist.predict_aasist import predict_aasist

        return load_aasist(repo, device), predict_aasist
    raise ValueError(f"unknown model: {name}")
