from pathlib import Path

import pytest

from main_study_scorer.config import MODELS, SPEECH_DATASETS
from main_study_scorer.inputs.local_audio_path import local_audio_path
from main_study_scorer.log.log_csv_path import log_csv_path
from main_study_scorer.output.score_csv_path import score_csv_path


def test_local_audio_path_replaces_the_folder():
    path = "outputs/main_study/modified_files/01_asvspoof_2019/identity/LA_E_1.wav"

    result = local_audio_path(path, "/workspace/data/main_study/modified_files")

    assert result == Path(
        "/workspace/data/main_study/modified_files/01_asvspoof_2019/identity/LA_E_1.wav"
    )


def test_local_audio_path_default_folder_keeps_the_path():
    path = "outputs/main_study/modified_files/05_sonics/trim_both/x.wav"

    assert local_audio_path(path, Path("outputs/main_study/modified_files")) == Path(path)


def test_local_audio_path_other_prefix_raises():
    with pytest.raises(ValueError, match="does not start with"):
        local_audio_path("outputs/main_study/trial/modified_files/a.wav", "/data")


def test_score_csv_path():
    assert score_csv_path("scores", "aasist", "01_asvspoof_2019") == Path(
        "scores/aasist_01_asvspoof_2019.csv"
    )


def test_log_csv_path():
    assert log_csv_path("scores", "aasist", "01_asvspoof_2019") == Path(
        "scores/aasist_01_asvspoof_2019_scorer_log.csv"
    )


def test_aasist_scores_only_speech():
    assert MODELS["aasist"]["datasets"] == SPEECH_DATASETS
    assert "05_sonics" not in SPEECH_DATASETS
    assert len(SPEECH_DATASETS) == 4
