from pathlib import Path

import pytest

from main_study_scorer.config import MODELS, SPEECH_DATASETS
from main_study_scorer.inputs.local_audio_path import local_audio_path
from main_study_scorer.log.log_csv_path import log_csv_path
from main_study_scorer.output.score_csv_path import score_csv_path
from main_study_scorer.provenance.weights_path import weights_path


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
    """The score file is in the folder of the model; the file name is unchanged."""
    assert score_csv_path("scores", "aasist", "01_asvspoof_2019") == Path(
        "scores/01_aasist/aasist_01_asvspoof_2019.csv"
    )
    assert score_csv_path("scores", "rawnet2", "04_in_the_wild") == Path(
        "scores/02_rawnet2/rawnet2_04_in_the_wild.csv"
    )


def test_log_csv_path():
    assert log_csv_path("scores", "aasist", "01_asvspoof_2019") == Path(
        "scores/01_aasist/aasist_01_asvspoof_2019_scorer_log.csv"
    )
    assert log_csv_path("scores", "rawnet2", "01_asvspoof_2019") == Path(
        "scores/02_rawnet2/rawnet2_01_asvspoof_2019_scorer_log.csv"
    )


def test_aasist_scores_only_speech():
    assert MODELS["aasist"]["datasets"] == SPEECH_DATASETS
    assert "05_sonics" not in SPEECH_DATASETS
    assert len(SPEECH_DATASETS) == 4


def test_weights_path_inside_or_outside_the_repository():
    """AASIST: relative path inside --model-repo (as before); RawNet2: absolute path."""
    assert weights_path("aasist", "/workspace/repos/aasist") == Path(
        "/workspace/repos/aasist/models/weights/AASIST.pth"
    )
    assert weights_path("aasist", "external/aasist") == Path(
        "external/aasist/models/weights/AASIST.pth"
    )
    assert weights_path("rawnet2", "/workspace/repos/asvspoof2021") == Path(
        "/workspace/weights/rawnet2/unpacked/pre_trained_DF_RawNet2.pth"
    )


def test_weights_path_override():
    assert weights_path("rawnet2", "/repo", "/data/rawnet2.pth") == Path("/data/rawnet2.pth")


def test_model_folders():
    """One folder per model, in the order of the plan, all different."""
    assert [model["folder"] for model in MODELS.values()] == ["01_aasist", "02_rawnet2"]


def test_aasist_settings_unchanged():
    aasist = MODELS["aasist"]
    assert aasist["input_samples"] == 64600
    assert aasist["default_repo"] == Path("/workspace/repos/aasist")
    assert aasist["weights"] == Path("models/weights/AASIST.pth")
    assert aasist["weights_sha256"] == (
        "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0"
    )
    assert aasist["repo_commit"] == "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"


def test_rawnet2_settings():
    rawnet2 = MODELS["rawnet2"]
    assert rawnet2["datasets"] == SPEECH_DATASETS
    assert rawnet2["modes"] == ["original", "full"]
    assert rawnet2["input_samples"] == 64600
    assert rawnet2["default_repo"] == Path("/workspace/repos/asvspoof2021")
    assert rawnet2["code_dir"] == Path("DF/Baseline-RawNet2")
    assert rawnet2["weights_sha256"] == (
        "52d8ad5f524a0f600c7c876d7a157a8f06c44a03504d0b2795c852f5e42c9127"
    )
    assert rawnet2["repo_commit"] == "9b33f5eca887bd3bf629e3fb79428cd9bb7ac972"
