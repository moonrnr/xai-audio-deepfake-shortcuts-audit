import pandas as pd
import pytest

from main_study_runner.config import DATASETS
from main_study_runner.recordings.read_recordings import read_recordings
from main_study_runner.recordings.select_recordings import select_recordings


def make_recordings() -> pd.DataFrame:
    """A small list like the one of 12a: 300 recordings per dataset, ids like 0001."""
    rows = []
    for dataset in DATASETS:
        labels = ["fake"] * 300 if dataset == "05_sonics" else ["bonafide", "spoof"] * 150
        for number, label in enumerate(labels):
            rows.append(
                {
                    "dataset": dataset,
                    "file_id": f"{number:04d}",
                    "label": label,
                    "path": f"datasets/{dataset}/{number:04d}.flac",
                    "resample_via_hz": 4000 if number % 3 == 0 else 8000,
                }
            )
    table = pd.DataFrame(rows)
    return table.sort_values(["dataset", "label", "file_id"]).reset_index(drop=True)


def test_read_recordings(tmp_path):
    path = tmp_path / "recordings.csv"
    make_recordings().to_csv(path, index=False)

    recordings = read_recordings(path)

    assert len(recordings) == 1500
    assert recordings["file_id"].iloc[0] == "0000"  # kept as text, not 0
    assert recordings["resample_via_hz"].dtype.kind == "i"


def test_read_recordings_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_recordings(tmp_path / "missing.csv")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda table: table.drop(columns="resample_via_hz"), "missing columns"),
        (lambda table: table.assign(resample_via_hz=6000), "resample_via_hz"),
        (lambda table: table.iloc[1:], "expected 300"),
        (lambda table: table.assign(file_id="same"), "duplicate"),
        (lambda table: table.replace({"dataset": {"05_sonics": "06_other"}}), "unknown"),
    ],
)
def test_read_recordings_errors(tmp_path, change, message):
    path = tmp_path / "recordings.csv"
    change(make_recordings()).to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        read_recordings(path)


def test_select_recordings_all():
    recordings = make_recordings()

    assert select_recordings(recordings, DATASETS).equals(recordings)


def test_select_recordings_dataset():
    selected = select_recordings(make_recordings(), ["05_sonics"])

    assert set(selected["dataset"]) == {"05_sonics"}
    assert len(selected) == 300


def test_select_recordings_limit():
    """The first N recordings per label, in the order of the list."""
    recordings = make_recordings()

    selected = select_recordings(recordings, ["01_asvspoof_2019", "05_sonics"], limit=3)

    counts = selected.groupby(["dataset", "label"]).size().to_dict()
    assert counts == {
        ("01_asvspoof_2019", "bonafide"): 3,
        ("01_asvspoof_2019", "spoof"): 3,
        ("05_sonics", "fake"): 3,
    }
    bonafide = recordings[
        (recordings["dataset"] == "01_asvspoof_2019") & (recordings["label"] == "bonafide")
    ]
    assert list(selected["file_id"].iloc[:3]) == list(bonafide["file_id"].iloc[:3])


def test_select_recordings_wrong_limit():
    with pytest.raises(ValueError, match="at least 1"):
        select_recordings(make_recordings(), DATASETS, limit=0)
