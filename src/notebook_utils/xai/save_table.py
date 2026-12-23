from pathlib import Path

import pandas as pd
from IPython.display import display


def save_table(table: pd.DataFrame, path: str | Path, digits: int = 3) -> None:
    """Save a table as CSV with the full values and show it rounded in the notebook.

    :param table: The table.
    :param path: Path of the CSV file.
    :param digits: Decimal places of the shown table.
    """
    table.to_csv(path, index=False)
    display(table.round(digits))
