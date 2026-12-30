import json
from pathlib import Path

from wash_fine_tuning.config import AUTHORS_WEIGHTS, WEIGHTS_FILE


def check_weights_file(model_dir: str | Path, fingerprint: dict) -> bool:
    """One folder of results always belongs to the same weights: maps that exist are skipped.

    - weights.json is there: its SHA-256 must be the one of these weights.
    - No weights.json and the folder has results: they belong to the weights of the authors
      (Stages 1-3 write no weights.json), so only the weights of the authors may go on there.
    - No weights.json, no results: with a saved epoch weights.json is written; with the weights
      of the authors nothing is written (as in Stages 1-3).

    :param model_dir: <output-dir>/<model>.
    :param fingerprint: weights_fingerprint of this command.
    :returns: True if weights.json was written.
    :raises ValueError: If the folder belongs to other weights (nothing is changed).
    """
    model_dir = Path(model_dir)
    path = model_dir / WEIGHTS_FILE
    authors = fingerprint["weights"] == AUTHORS_WEIGHTS
    name = "the weights of the authors" if authors else fingerprint["weights"]
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["sha256"] != fingerprint["sha256"]:
            raise ValueError(
                f"{model_dir} has the results of other weights ({saved['weights']}, SHA-256 "
                f"{saved['sha256']}), not of {name}; nothing was changed. Use "
                "another --output-dir"
            )
        return False
    has_results = model_dir.is_dir() and any(model_dir.iterdir())
    if authors:
        return False
    if has_results:
        raise ValueError(
            f"{model_dir} has results of the weights of the authors (no {WEIGHTS_FILE}), not of "
            f"{name}; nothing was changed. Use another --output-dir"
        )
    model_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    return True
