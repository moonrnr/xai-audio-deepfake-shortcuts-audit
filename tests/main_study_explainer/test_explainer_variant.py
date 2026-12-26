from pathlib import Path

import pandas as pd
import pytest

from main_study_explainer.config import DEFAULT_RAW_DIR, VARIANT_NAME
from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_explainer.output.check_variant_file import check_variant_file
from main_study_explainer.parse_arguments import parse_arguments
from main_study_explainer.scores.scorer_score import scorer_score
from main_study_scorer.output.score_csv_path import score_csv_path


def test_audio_file_path_identity_is_as_before():
    """Without a variant the path is the one of all runs before 0.5.0."""
    path = audio_file_path("audio", "01_asvspoof_2019", "LA_E_1")
    assert path == Path("audio/01_asvspoof_2019/identity/LA_E_1.wav")


def test_audio_file_path_variants():
    """A run of the modification study is its folder; a codec run is read from its WAV file."""
    assert audio_file_path("a", "04_in_the_wild", "395", "trim_both") == Path(
        "a/04_in_the_wild/trim_both/395.wav"
    )
    assert audio_file_path("a", "05_sonics", "s", "aac_24") == Path("a/05_sonics/aac_24/s.wav")
    with pytest.raises(ValueError):
        audio_file_path("a", "05_sonics", "s", "trim")


def test_new_options_defaults_and_choices():
    """Old commands get identity and the old raw folder; --variant takes only runs of the study."""
    args = parse_arguments(["--model", "aasist"])
    assert (args.variant, Path(args.raw_dir)) == ("identity", Path(DEFAULT_RAW_DIR))
    args = parse_arguments(
        ["--model", "sonics_5s", "--variant", "lowpass_3000", "--raw-dir", "raw_04"]
    )
    assert (args.variant, args.raw_dir) == ("lowpass_3000", "raw_04")
    with pytest.raises(SystemExit):
        parse_arguments(["--model", "aasist", "--variant", "trim"])


def test_check_variant_file(tmp_path):
    """identity writes nothing; another variant is written once and then must stay the same; a
    folder with identity maps (no file) is refused for another variant."""
    check_variant_file(tmp_path / "identity_run", "identity")
    assert not (tmp_path / "identity_run").exists()
    check_variant_file(tmp_path / "run_04", "trim_both")
    assert (tmp_path / "run_04" / VARIANT_NAME).read_text() == "trim_both\n"
    check_variant_file(tmp_path / "run_04", "trim_both")
    with pytest.raises(ValueError):
        check_variant_file(tmp_path / "run_04", "identity")
    (tmp_path / "run_03").mkdir()
    (tmp_path / "run_03" / "aasist_explainer_log.csv").write_text("started_utc\n")
    with pytest.raises(ValueError):
        check_variant_file(tmp_path / "run_03", "trim_both")


def test_scorer_score_of_another_run(tmp_path):
    """The score of the run of --variant is read; identity stays the default."""
    path = score_csv_path(tmp_path, "aasist", "01_asvspoof_2019")
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "run": ["identity", "trim_both"],
            "mode": "original",
            "file_id": "LA_E_1",
            "status": "ok",
            "score_bonafide": [2.0, 0.5],
            "score_spoof": [1.0, 1.5],
        }
    ).to_csv(path, index=False)
    args = (tmp_path, "aasist", "01_asvspoof_2019", "original", "LA_E_1")
    assert scorer_score(*args) == pytest.approx(1.0)
    assert scorer_score(*args, "trim_both") == pytest.approx(-1.0)
