import pandas as pd

from audio_modifier.config import REPORT_NA_VALUES


def report_table(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    """Table of some report columns, with the numbers read as numbers.

    :param rows: Report rows returned by run_program (with input_path as a Path).
    :param columns: Report columns to show.
    :returns: One row per run: file_id (the input file name without extension) and the
        columns; placeholders become NaN and columns of numbers become numbers.
    """
    table = pd.DataFrame(rows)
    table.insert(0, "file_id", [path.stem for path in table["input_path"]])
    table = table[["file_id", *columns]]
    table = table.mask(table.isin(REPORT_NA_VALUES))  # placeholders -> NaN
    for column in columns:
        numbers = pd.to_numeric(table[column], errors="coerce")
        if numbers.notna().sum() == table[column].notna().sum():  # a column of numbers
            table[column] = numbers
    return table
