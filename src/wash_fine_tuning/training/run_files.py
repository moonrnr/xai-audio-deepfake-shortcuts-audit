import csv
import json
from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import (
    DEPENDENCE_FILE,
    EPOCH_FILE,
    MEASUREMENTS_FILE,
    SETTINGS_FILE,
    STEP_COLUMNS,
    STEPS_FILE,
    WITH_SILENCE_FILE,
    WITHOUT_SILENCE_FILE,
)


def run_paths(models_dir: str | Path, results_dir: str | Path, run: str) -> dict:
    """Files of a run: the models in <models_dir>/<run>/, the settings and steps.csv in
    <results_dir>/<run>/."""
    results = Path(results_dir) / run
    return {
        "models": Path(models_dir) / run,
        "settings": results / SETTINGS_FILE,
        "steps": results / STEPS_FILE,
        "measurements": results / MEASUREMENTS_FILE,
        "dependence": results / DEPENDENCE_FILE,
        "with_silence": results / WITH_SILENCE_FILE,
        "without_silence": results / WITHOUT_SILENCE_FILE,
    }


def check_settings(path: str | Path, settings: dict, version: str) -> bool:
    """Write the settings of a new run, or check that a run in the folder has the same settings.

    :param path: settings.json of the run.
    :param settings: Settings of this command (JSON values).
    :param version: Version of the program, written for the record (not compared).
    :returns: True if the run is new.
    :raises ValueError: If the folder has a run with other settings.
    """
    path = Path(path)
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))["settings"]
        if saved != settings:
            changed = sorted(
                key for key in {**saved, **settings} if saved.get(key) != settings.get(key)
            )
            raise ValueError(
                f"{path.parent} has a run with other settings ({', '.join(changed)}); "
                "use another --run or the same settings"
            )
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"settings": settings, "version": version}, indent=2)
    path.write_text(text + "\n", encoding="utf-8")
    return True


def saved_epochs(models: str | Path) -> list[int]:
    """Epochs with a saved model (epoch_<k>.pt), 1, 2, ... without a gap.

    :raises ValueError: If an epoch is missing between saved epochs.
    """
    prefix, suffix = EPOCH_FILE.split("{epoch}")
    epochs = sorted(
        int(path.name[len(prefix) : -len(suffix)])
        for path in Path(models).glob(EPOCH_FILE.format(epoch="*"))
    )
    if epochs != list(range(1, len(epochs) + 1)):
        raise ValueError(f"{models}: the saved epochs {epochs} have a gap")
    return epochs


def keep_epochs(path: str | Path, epochs: list[int]) -> int:
    """Remove the rows of a file of a run (steps.csv, the measurement files) whose epoch is not
    in epochs; the other rows stay exactly as they are (read and written as text).

    :returns: Number of removed rows.
    """
    path = Path(path)
    if not path.is_file():
        return 0
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    keep = rows["epoch"].astype(int).isin(epochs)
    if keep.all():
        return 0
    temporary = path.with_name(path.name + ".tmp")
    rows[keep].to_csv(temporary, index=False)
    temporary.replace(path)
    return int((~keep).sum())


def keep_saved_epochs(steps: str | Path, epochs: list[int]) -> int:
    """Remove the rows of steps.csv of epochs without a saved model (a run stopped after its rows
    were written and before its model was saved).

    :returns: Number of removed rows.
    """
    return keep_epochs(steps, epochs)


def measured_epochs(dependence: str | Path) -> list[int]:
    """Epochs with a complete measurement: dependence.csv is the last of its four files."""
    path = Path(dependence)
    if not path.is_file():
        return []
    return sorted(int(epoch) for epoch in pd.read_csv(path, usecols=["epoch"])["epoch"])


def append_rows(path: str | Path, rows: list[dict], columns: list[str]) -> None:
    """Add rows to a file of a run (with the header if the file is new); None = empty cell."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with open(path, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if new:
            writer.writeheader()
        for row in rows:
            writer.writerow(
                {column: "" if row[column] is None else row[column] for column in columns}
            )


def append_steps(steps: str | Path, rows: list[dict]) -> None:
    """Add the rows of one epoch to steps.csv (with the header if the file is new)."""
    append_rows(steps, rows, STEP_COLUMNS)
