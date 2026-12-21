from collections.abc import Callable
from pathlib import Path

from main_study_scorer.config import MODELS


def load_model(
    name: str, repo: str | Path, weights: str | Path, device: str
) -> tuple[object, Callable]:
    """Load a model and return it with its prediction function.

    The loader of a model is imported only when that model is chosen, so a new model needs
    only its own files (models/<name>/load_<name>.py, predict_<name>.py), one entry in
    config.MODELS and one branch here.

    :param name: Key of config.MODELS, e.g. "aasist".
    :param repo: Folder with the authors' repository of the model.
    :param weights: Weights file of the model (weights_path).
    :param device: "cuda" or "cpu".
    :returns: (model, predict), where predict(model, model_input, device) returns
        (score_bonafide, score_spoof); SONICS has no score_bonafide (None).
    :raises ValueError: If the model is unknown.
    """
    if name == "aasist":
        from main_study_scorer.models.aasist.load_aasist import load_aasist
        from main_study_scorer.models.aasist.predict_aasist import predict_aasist

        return load_aasist(repo, weights, device), predict_aasist
    if name == "rawnet2":
        from main_study_scorer.models.rawnet2.load_rawnet2 import load_rawnet2
        from main_study_scorer.models.rawnet2.predict_rawnet2 import predict_rawnet2

        return load_rawnet2(repo, weights, device), predict_rawnet2
    # the same model code for both; only the fine-tuned weights file differs (config.MODELS)
    if name in ("wav2vec_la", "wav2vec_df"):
        from main_study_scorer.models.wav2vec.load_wav2vec import load_wav2vec
        from main_study_scorer.models.wav2vec.predict_wav2vec import predict_wav2vec

        return load_wav2vec(repo, weights, device), predict_wav2vec
    # the same model code for both; the checkpoint (config.json and weights) differs
    if name in ("sonics_5s", "sonics_120s"):
        from main_study_scorer.models.sonics.load_sonics import load_sonics
        from main_study_scorer.models.sonics.predict_sonics import predict_sonics

        model = MODELS[name]
        return (
            load_sonics(repo, weights, model["hf_config"], model["input_samples"], device),
            predict_sonics,
        )
    raise ValueError(f"unknown model: {name}")
