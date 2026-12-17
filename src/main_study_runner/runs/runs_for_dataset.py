from main_study_runner.config import RUNS, SKIPPED_RUNS


def runs_for_dataset(dataset: str) -> list[str]:
    """Names of the runs of one dataset, in the order of RUNS, without its SKIPPED_RUNS.

    :param dataset: Name of the dataset, e.g. "05_sonics".
    :returns: Run names, e.g. ["identity", "gain_-6", ...].
    """
    skipped = SKIPPED_RUNS.get(dataset, [])
    return [run for run in RUNS if run not in skipped]
