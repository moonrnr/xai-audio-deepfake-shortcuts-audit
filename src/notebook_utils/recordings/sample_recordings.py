from pathlib import Path

import pandas as pd

from xai_audio_deepfake_shortcuts_audit.features.read_feature_table import read_feature_table


def sample_recordings(metadata_dir: str | Path, plan: list, random_state: int) -> pd.DataFrame:
    """Draw one random recording per metadata file and conditions.

    :param metadata_dir: Folder with the metadata CSV files of notebook 08.
    :param plan: List of (file name, {column: value}); one recording is drawn for each entry
        from the rows where every column has its value.
    :param random_state: Seed of the random draw (the same seed gives the same recordings).
    :returns: One row per plan entry with all metadata columns, in the order of the plan.
    :raises FileNotFoundError: If a metadata file does not exist.
    :raises ValueError: If no row matches the conditions of an entry.
    """
    recordings = []
    for file_name, conditions in plan:
        metadata = read_feature_table(Path(metadata_dir) / file_name)
        for column, value in conditions.items():
            metadata = metadata[metadata[column] == value]
        recordings.append(metadata.sample(1, random_state=random_state).iloc[0])
    return pd.DataFrame(recordings)
