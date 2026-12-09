import pytest
from gain_helpers import write_tones
from report_helpers import read_report

from audio_modifier.cli import main
from audio_modifier.config import FEATURE_NAMES, NO_CHANGE, NOT_MEASURED, PARAMETER_COLUMNS


@pytest.mark.parametrize("gain_args", [["--gain", "-6"], ["--gain=-6"], ["--gain", "2.5"]])
def test_cli_gain(tmp_path, capsys, gain_args):
    write_tones(tmp_path / "in.flac", "PCM_16", peak=0.25)

    code = main([str(tmp_path / "in.flac"), str(tmp_path / "out.flac"), *gain_args])

    assert code == 0
    assert "(gain, flac16)" in capsys.readouterr().out
    assert (tmp_path / "out.flac").exists()


@pytest.mark.parametrize(
    "gain_args",
    [["--gain", "nan"], ["--gain", "inf"], ["--gain=-inf"], ["--gain", "-inf"], ["--gain", "abc"]],
)
def test_cli_gain_not_finite(tmp_path, capsys, gain_args):
    """argparse refuses the value: exit code 2, no file."""
    write_tones(tmp_path / "in.flac", "PCM_16")

    with pytest.raises(SystemExit) as exit_info:
        main([str(tmp_path / "in.flac"), str(tmp_path / "out.flac"), *gain_args])

    assert exit_info.value.code == 2
    assert "--gain" in capsys.readouterr().err
    assert not (tmp_path / "out.flac").exists()


def test_cli_gain_with_identity(tmp_path, capsys):
    write_tones(tmp_path / "in.flac", "PCM_16")

    with pytest.raises(SystemExit) as exit_info:
        main([str(tmp_path / "in.flac"), str(tmp_path / "out.flac"), "--gain", "-6", "--identity"])

    assert exit_info.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_cli_gain_report(tmp_path, capsys):
    """--gain -6 --report: gain_db is -6.0, every other parameter NO_CHANGE."""
    write_tones(tmp_path / "in.flac", "PCM_16")
    report = tmp_path / "r.csv"

    code = main(
        [
            str(tmp_path / "in.flac"),
            str(tmp_path / "out.flac"),
            "--gain",
            "-6",
            "--report",
            str(report),
        ]
    )

    assert code == 0
    _, rows = read_report(report)
    assert rows[0]["modification"] == "gain"
    assert rows[0]["gain_db"] == "-6.0"
    assert all(rows[0][column] == NO_CHANGE for column in PARAMETER_COLUMNS if column != "gain_db")


def test_cli_gain_clipping_report(tmp_path, capsys):
    """Clipping with --report (flac16; wav-float has no range since 0.9.0): exit 1, no file,
    error row with the message, features before measured, features after NOT_MEASURED."""
    write_tones(tmp_path / "in.wav", "FLOAT", peak=0.5)
    report = tmp_path / "r.csv"

    code = main(
        [
            str(tmp_path / "in.wav"),
            str(tmp_path / "out.flac"),
            "--gain",
            "+12",
            "--output-format",
            "flac16",
            "--report",
            str(report),
        ]
    )

    assert code == 1
    assert "would clip (flac16)" in capsys.readouterr().err
    assert not (tmp_path / "out.flac").exists()
    _, rows = read_report(report)
    row = rows[0]
    assert row["status"] == "error"
    assert row["error"].endswith(
        "largest gain without clipping: +6.02 dB; or use --output-format wav-float"
    )
    assert row["gain_db"] == "12.0"
    for name in FEATURE_NAMES:
        assert row[f"{name}_before"] != NOT_MEASURED, name
        assert row[f"{name}_after"] == NOT_MEASURED, name
