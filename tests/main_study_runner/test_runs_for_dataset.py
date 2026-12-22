from main_study_runner.config import DATASETS, RUNS
from main_study_runner.runs.runs_for_dataset import runs_for_dataset


def test_runs_for_dataset_speech():
    """A speech dataset has all 11 runs in the order of RUNS."""
    runs = runs_for_dataset("01_asvspoof_2019")

    assert runs == list(RUNS)
    assert len(runs) == 11


def test_runs_for_dataset_sonics():
    """SONICS has no MP3 runs: 8 runs."""
    runs = runs_for_dataset("05_sonics")

    assert len(runs) == 8
    assert not [run for run in runs if run.startswith("mp3")]
    assert runs[0] == "identity"


def test_runs_for_dataset_total():
    """300 recordings per dataset give 15,600 runs (plan, section 5)."""
    assert sum(300 * len(runs_for_dataset(dataset)) for dataset in DATASETS) == 15600
