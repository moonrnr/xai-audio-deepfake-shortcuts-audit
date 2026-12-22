import pandas as pd

from main_study_explainer.inputs.recordings_for_model import recordings_for_model
from main_study_explainer.scores.explained_from_scorer import explained_from_scorer
from main_study_explainer.scores.scorer_score import scorer_score


def pilot_csv(tmp_path):
    path = tmp_path / "pilot.csv"
    pd.DataFrame(
        {
            "dataset": ["01_asvspoof_2019", "04_in_the_wild", "05_sonics", "05_sonics"],
            "file_id": ["LA_E_1", "0601", "fake_1", "fake_2"],
            "label": ["bonafide", "spoof", "fake", "fake"],
        }
    ).to_csv(path, index=False)
    return path


def test_recordings_for_model(tmp_path):
    speech = recordings_for_model(pilot_csv(tmp_path), "aasist", None)
    assert speech["file_id"].tolist() == ["LA_E_1", "0601"]  # text, the leading 0 is kept
    songs = recordings_for_model(pilot_csv(tmp_path), "sonics_120s", 1)
    assert songs["file_id"].tolist() == ["fake_1"]


def test_scores_of_the_scorer(tmp_path, capsys):
    assert explained_from_scorer(2.0, -3.0) == 5.0
    assert explained_from_scorer(float("nan"), 1.5) == 1.5  # SONICS
    assert scorer_score(tmp_path, "aasist", "01_asvspoof_2019", "original", "LA_E_1") is None
    assert "WARNING" in capsys.readouterr().out
