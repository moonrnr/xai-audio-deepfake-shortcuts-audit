from pathlib import Path

import pandas as pd


def last_log_rows(path: str | Path) -> pd.DataFrame:
    """The last row of every recording in a map log of wash_fine_tuning.

    A recording can have an error row and later an ok row, because the program was started again;
    only its last row counts, whatever its status.

    :param path: The log (<model>_explainer_log.csv).
    :returns: One row per file_id (file_id and raw_shape as text), in the order of the log.
    """
    log = pd.read_csv(path, dtype={"file_id": str, "raw_shape": str}, float_precision="round_trip")
    return log.drop_duplicates("file_id", keep="last").reset_index(drop=True)
