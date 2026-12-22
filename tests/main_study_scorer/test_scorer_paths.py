from pathlib import Path

import pytest

from main_study_scorer.cli import main
from main_study_scorer.config import FAIRSEQ_DIR, MODELS, SPEECH_DATASETS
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
    assert score_csv_path("scores", "wav2vec_la", "01_asvspoof_2019") == Path(
        "scores/03_wav2vec_la/wav2vec_la_01_asvspoof_2019.csv"
    )
    assert log_csv_path("scores", "wav2vec_df", "04_in_the_wild") == Path(
        "scores/04_wav2vec_df/wav2vec_df_04_in_the_wild_scorer_log.csv"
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
    assert [model["folder"] for model in MODELS.values()] == [
        "01_aasist",
        "02_rawnet2",
        "03_wav2vec_la",
        "04_wav2vec_df",
        "05_sonics_5s",
        "06_sonics_120s",
    ]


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


@pytest.mark.parametrize(
    ("name", "weights", "weights_sha256"),
    [
        (
            "wav2vec_la",
            "/workspace/weights/ssl_anti_spoofing/LA_model.pth",
            "bd6f36097259fe54e7004eb983651e5304d807be81156dbd04faccb70d91e10c",
        ),
        (
            "wav2vec_df",
            "/workspace/weights/ssl_anti_spoofing/Best_LA_model_for_DF.pth",
            "1cf904f1d84c867c278cd42161df5367939d61cc28bfefd239bc995af59c2804",
        ),
    ],
)
def test_wav2vec_settings(name, weights, weights_sha256):
    model = MODELS[name]
    assert model["datasets"] == SPEECH_DATASETS
    assert model["modes"] == ["original", "full"]
    assert model["input_samples"] == 64600
    assert model["default_repo"] == Path("/workspace/repos/SSL_Anti-spoofing")
    assert weights_path(name, model["default_repo"]) == Path(weights)
    assert model["weights_sha256"] == weights_sha256
    assert model["xlsr"] == Path("xlsr2_300m.pt")
    assert model["xlsr_sha256"] == (
        "b08927597f2c9eb2ebd7dcc3ac78ee4b5f6021cbac4b3a6c5a9deec445d80ed9"
    )
    assert model["repo_commit"] == "4acaa61dcef5f7610f43aa4d0b29c4559b970cd2"
    assert model["weights_option"] is False
    assert model["patched_files"] == [
        f"{FAIRSEQ_DIR}/{relative}"
        for relative in [
            "checkpoint_utils.py",
            "data/data_utils.py",
            "data/indexed_dataset.py",
            "modules/dynamic_crf_layer.py",
        ]
    ]


def test_other_models_have_no_xlsr_and_no_patches():
    """AASIST and RawNet2 are checked as before: --weights allowed, git_commit, no XLS-R."""
    for name in ["aasist", "rawnet2"]:
        assert not {"xlsr", "patched_files", "patch_checks", "weights_option"} & set(MODELS[name])


def test_speech_models_keep_their_input():
    """No "input" key: the speech models get fit_length (prepare_input), no config.json."""
    for name in ["aasist", "rawnet2", "wav2vec_la", "wav2vec_df"]:
        assert not {"input", "hf_config", "mode_note"} & set(MODELS[name])


@pytest.mark.parametrize("name", ["wav2vec_la", "wav2vec_df"])
def test_weights_option_refused_for_wav2vec(name, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--model", name, "--dataset", "all", "--weights", "/data/x.pth"])

    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert f"--weights is not available for {name}" in err
    # the message of 0.4.0, unchanged
    assert "and the authors' code loads XLS-R from <model-repo>/xlsr2_300m.pt" in err


@pytest.mark.parametrize(
    ("name", "folder", "max_len", "weights_sha256", "config_sha256", "revision"),
    [
        (
            "sonics_5s",
            "sonics-spectttra-alpha-5s",
            80000,
            "bc816c92de53936a0de519e88f54337ef3a6df13731b17d69c84a85f95f4db2e",
            "92d133b34b6de96988fb6f516883b7f08adb0456a4d0676598fb1b996d25e828",
            "d30e3553a5ab08a171bdffdbbd2d792ac7970d65",
        ),
        (
            "sonics_120s",
            "sonics-spectttra-alpha-120s",
            1920000,
            "082df7e387041b654315656efb891c07f831dcb01f9c047b74d33b2777a8373b",
            "3d89514e687194691661af57a9df0077f60d46a92480ad91840375e8ba2315b9",
            "094b32a5545098a71c113f6ae9d5c55310564268",
        ),
    ],
)
def test_sonics_settings(name, folder, max_len, weights_sha256, config_sha256, revision):
    model = MODELS[name]
    checkpoint = Path("/workspace/weights/sonics") / folder
    assert model["datasets"] == ["05_sonics"]
    assert model["modes"] == ["original"]
    assert model["input"] == "sonics"
    assert model["input_samples"] == max_len
    assert model["default_repo"] == Path("/workspace/repos/sonics")
    assert weights_path(name, model["default_repo"]) == checkpoint / "pytorch_model.bin"
    assert model["weights_sha256"] == weights_sha256
    assert model["hf_config"] == checkpoint / "config.json"
    assert model["hf_config_sha256"] == config_sha256
    assert model["hf_repo"] == f"awsaf49/{folder}"
    assert model["hf_revision"] == revision
    assert model["repo_commit"] == "9156ffad151f797c71556923c4a02fa01fa8fc91"
    assert model["weights_option"] is False
    assert "patched_files" not in model  # normal git commit check


@pytest.mark.parametrize("name", ["sonics_5s", "sonics_120s"])
def test_weights_option_refused_for_sonics(name, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--model", name, "--dataset", "all", "--weights", "/data/x.bin"])

    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert f"--weights is not available for {name}" in err
    assert "config.json is read from the same folder" in err


@pytest.mark.parametrize("name", ["sonics_5s", "sonics_120s"])
def test_full_mode_refused_for_sonics(name, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--model", name, "--dataset", "all", "--mode", "full"])

    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert f"{name} has no mode(s) ['full']" in err
    assert "there is no full mode" in err


@pytest.mark.parametrize("name", ["sonics_5s", "sonics_120s"])
def test_speech_dataset_refused_for_sonics(name, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--model", name, "--dataset", "01_asvspoof_2019"])

    assert stop.value.code == 2
    assert f"{name} does not score ['01_asvspoof_2019']" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["aasist", "rawnet2", "wav2vec_la", "wav2vec_df"])
def test_sonics_dataset_refused_for_speech_models(name, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--model", name, "--dataset", "05_sonics"])

    assert stop.value.code == 2
    assert f"{name} does not score ['05_sonics']" in capsys.readouterr().err
