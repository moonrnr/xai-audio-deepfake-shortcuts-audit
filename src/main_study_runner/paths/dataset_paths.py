from pathlib import Path

from main_study_runner.config import LOG_NAME, REPORT_NAME


def dataset_paths(reports_dir: str | Path, dataset: str) -> dict[str, Path]:
    """Paths of the report of audio-modifier and of the runner log of one dataset.

    :param reports_dir: Folder of the reports.
    :param dataset: Name of the dataset.
    :returns: {"report": <reports_dir>/<dataset>_report.csv,
        "log": <reports_dir>/<dataset>_runner_log.csv}.
    """
    reports_dir = Path(reports_dir)
    return {
        "report": reports_dir / REPORT_NAME.format(dataset=dataset),
        "log": reports_dir / LOG_NAME.format(dataset=dataset),
    }
