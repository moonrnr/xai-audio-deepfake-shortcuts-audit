"""The table at the end of run_stage_4.sh: all rows of measurements.csv of the given runs, one
below the other (with epoch 0), and the reminder when dependence.csv may be opened. It never reads
dependence.csv. Only reads files.

  python scripts/wash_fine_tuning/stage_4_table.py --results-dir DIR --runs trial_0.01 trial_0.1
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import DEPENDENCE_FILE, DEPENDENCE_NOTE, MEASUREMENTS_FILE


def measurement_table(results_dir, runs):
    """The rows of measurements.csv of the runs (a column run first) and the runs without it."""
    tables, missing = [], []
    for run in runs:
        path = Path(results_dir) / run / MEASUREMENTS_FILE
        if path.is_file():
            tables.append(pd.read_csv(path).assign(run=run))
        else:
            missing.append(run)
    if not tables:
        return pd.DataFrame(), missing
    table = pd.concat(tables, ignore_index=True)
    return table[["run", *[column for column in table.columns if column != "run"]]], missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args(argv)
    table, missing = measurement_table(args.results_dir, args.runs)
    print(f"\nMeasurements on the measurement list ({MEASUREMENTS_FILE}), evaluation mode:")
    if not table.empty:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(table.round(3).to_string(index=False))
    for run in missing:
        print(f"  {run}: no {MEASUREMENTS_FILE} yet")
    print(f"\n{DEPENDENCE_FILE} of every run: {DEPENDENCE_NOTE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
