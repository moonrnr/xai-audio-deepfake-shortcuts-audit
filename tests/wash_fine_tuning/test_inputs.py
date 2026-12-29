import pandas as pd
import pytest

from main_study_runner.recordings.select_recordings import select_recordings
from wash_fine_tuning.config import MODEL
from wash_fine_tuning.inputs.missing_files import missing_files
from wash_fine_tuning.inputs.read_recordings import read_recordings


def test_missing_files(tmp_path):
    """Every recording is looked for in the folder of its own dataset, in both versions."""
    audio_dir, repo = tmp_path / "audio", tmp_path / "aasist"
    recordings = pd.DataFrame(
        {"dataset": ["01_asvspoof_2019", "04_in_the_wild"], "file_id": ["LA_E_1", "7"]}
    )
    for dataset, file_id in zip(recordings["dataset"], recordings["file_id"], strict=True):
        for version in ("identity", "trim_both"):
            (audio_dir / dataset / version).mkdir(parents=True, exist_ok=True)
            (audio_dir / dataset / version / f"{file_id}.wav").touch()
    (repo / "config").mkdir(parents=True)
    (repo / "config" / "AASIST-L.conf").touch()
    (audio_dir / "04_in_the_wild" / "trim_both" / "7.wav").unlink()

    missing = missing_files(audio_dir, recordings, repo, MODEL)

    assert missing == [
        audio_dir / "04_in_the_wild" / "trim_both" / "7.wav",
        repo / "models" / "weights" / "AASIST-L.pth",
    ]


def write_list(path, rows):
    pd.DataFrame(rows, columns=["dataset", "file_id", "label"]).to_csv(path, index=False)
    return path


def test_read_recordings(tmp_path):
    """file_id stays text; a recording twice, an unknown label or a missing column stops it."""
    rows = [("04_in_the_wild", "0601", "bonafide"), ("01_asvspoof_2019", "LA_E_1", "spoof")]
    recordings = read_recordings(write_list(tmp_path / "ok.csv", rows))
    assert recordings["file_id"].tolist() == ["0601", "LA_E_1"]
    with pytest.raises(ValueError, match="twice"):
        read_recordings(write_list(tmp_path / "twice.csv", rows + rows[:1]))
    with pytest.raises(ValueError, match="unknown labels"):
        read_recordings(write_list(tmp_path / "label.csv", [("04_in_the_wild", "1", "fake")]))
    pd.DataFrame({"file_id": ["1"], "label": ["spoof"]}).to_csv(tmp_path / "no.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        read_recordings(tmp_path / "no.csv")


def test_eval_300_of_the_repo():
    """eval_300 of notebook 19a (Stage 1): 300 recordings; --limit 2 = 4 recordings."""
    path = "results/wash_fine_tuning/19a_wash_lists_output/eval_300.csv"
    recordings = read_recordings(path)
    assert recordings["label"].value_counts().to_dict() == {"bonafide": 150, "spoof": 150}
    limited = select_recordings(recordings, ["01_asvspoof_2019"], 2)
    assert limited["label"].tolist() == ["bonafide", "bonafide", "spoof", "spoof"]


def test_maps_215_of_the_repo():
    """maps_215 of notebook 19a: 215 recordings; --limit 2 = 2 per dataset and label = 16."""
    path = "results/wash_fine_tuning/19a_wash_lists_output/maps_215.csv"
    recordings = read_recordings(path)
    assert len(recordings) == 215
    datasets = list(dict.fromkeys(recordings["dataset"]))
    assert len(select_recordings(recordings, datasets, 2)) == 16
