from pathlib import Path

from main_study_scorer.provenance.sha256_file import sha256_file
from wash_fine_tuning.config import AUTHORS_WEIGHTS, MODEL


def weights_fingerprint(weights: str | Path | None) -> dict:
    """What names the weights of a run (without torch).

    :param weights: A saved epoch (--weights) or None for the weights of the authors.
    :returns: {"weights": "authors" or the path, "sha256": SHA-256 of the file}; for the
        authors the expected SHA-256 of config.MODEL (load_aasist_model checks it).
    """
    if weights is None:
        return {"weights": AUTHORS_WEIGHTS, "sha256": MODEL["weights_sha256"]}
    return {"weights": str(weights), "sha256": sha256_file(weights)}
