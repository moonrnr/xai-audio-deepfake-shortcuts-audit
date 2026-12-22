from pathlib import Path

import pytest

from main_study_runner.paths.dataset_paths import dataset_paths
from main_study_runner.paths.decoded_path import decoded_path
from main_study_runner.paths.output_path import output_path


@pytest.mark.parametrize(
    ("run", "name"),
    [
        ("identity", "LA_E_1.wav"),
        ("resample", "LA_E_1.wav"),
        ("mp3_32", "LA_E_1.mp3"),
        ("aac_96", "LA_E_1.m4a"),
    ],
)
def test_output_path(run, name):
    path = output_path(Path("out"), "02_asvspoof_2021_la", run, "LA_E_1")

    assert path == Path("out") / "02_asvspoof_2021_la" / run / name


def test_output_path_text_folder():
    assert output_path("out", "05_sonics", "identity", "fake_1") == Path(
        "out/05_sonics/identity/fake_1.wav"
    )


def test_output_path_unknown_run():
    with pytest.raises(ValueError, match="unknown run"):
        output_path("out", "05_sonics", "mp3_64", "fake_1")


def test_decoded_path():
    assert decoded_path("out/d/mp3_32/a.mp3") == Path("out/d/mp3_32/a.wav")
    assert decoded_path(Path("out/d/aac_24/a.m4a")) == Path("out/d/aac_24/a.wav")


def test_decoded_path_not_a_codec_file():
    with pytest.raises(ValueError, match="not a codec file"):
        decoded_path("out/d/identity/a.wav")


def test_dataset_paths():
    assert dataset_paths("reports", "04_in_the_wild") == {
        "report": Path("reports/04_in_the_wild_report.csv"),
        "log": Path("reports/04_in_the_wild_runner_log.csv"),
    }
