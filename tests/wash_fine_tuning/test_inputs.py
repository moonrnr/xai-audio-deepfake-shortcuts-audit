import pandas as pd
import pytest

from main_study_runner.recordings.select_recordings import select_recordings
from wash_fine_tuning.config import LIST_D_PATH, MODELS, RANDOM_LIST_PATH
from wash_fine_tuning.inputs.missing_files import missing_files
from wash_fine_tuning.inputs.read_list_d import read_list_d
from wash_fine_tuning.inputs.read_random_recordings import read_random_recordings


def test_list_d_of_the_repo():
    list_d = read_list_d(LIST_D_PATH)
    assert len(list_d) == 300
    assert list_d["label"].value_counts().to_dict() == {"bonafide": 150, "spoof": 150}
    assert list_d["file_id"].str.startswith("LA_E_").all()


def test_list_d_with_a_missing_recording_stops(tmp_path):
    recordings = pd.read_csv(LIST_D_PATH, dtype={"file_id": str})
    path = tmp_path / "list.csv"
    recordings.drop(index=0).to_csv(path, index=False)
    with pytest.raises(ValueError, match="150 \\+ 150"):
        read_list_d(path)


def test_chosen_recordings_of_the_repo():
    """The recordings of every part, in the order of the lists: list D (scores, maps of aasist_l),
    the 50 random recordings of 15a (maps of aasist), their first 5 + 5 (times); --limit 2 gives
    four recordings in every part."""
    list_d = read_list_d(LIST_D_PATH)
    random = read_random_recordings(RANDOM_LIST_PATH)
    assert random["label"].value_counts().to_dict() == {"bonafide": 25, "spoof": 25}
    assert set(random["file_id"]) <= set(list_d["file_id"])
    times = select_recordings(random, ["01_asvspoof_2019"], 5)

    assert select_recordings(list_d, ["01_asvspoof_2019"], None).equals(list_d)
    assert select_recordings(random, ["01_asvspoof_2019"], None).equals(random)
    assert (
        times["file_id"].tolist()
        == random["file_id"].tolist()[:5] + random["file_id"].tolist()[25:30]
    )
    assert times["file_id"].tolist()[:2] == ["LA_E_8983191", "LA_E_2405723"]
    for chosen in (list_d, random, times):
        limited = select_recordings(chosen, ["01_asvspoof_2019"], 2)
        assert limited["label"].tolist() == ["bonafide", "bonafide", "spoof", "spoof"]


def test_missing_files(tmp_path):
    audio_dir, repo = tmp_path / "audio", tmp_path / "aasist"
    for version in ("identity", "trim_both"):
        (audio_dir / "01_asvspoof_2019" / version).mkdir(parents=True)
        (audio_dir / "01_asvspoof_2019" / version / "LA_E_1.wav").touch()
    (repo / "config").mkdir(parents=True)
    (repo / "config" / "AASIST-L.conf").touch()
    (audio_dir / "01_asvspoof_2019" / "trim_both" / "LA_E_1.wav").unlink()

    missing = missing_files(audio_dir, ["LA_E_1"], repo, MODELS["aasist_l"])

    assert missing == [
        audio_dir / "01_asvspoof_2019" / "trim_both" / "LA_E_1.wav",
        repo / "models" / "weights" / "AASIST-L.pth",
    ]
