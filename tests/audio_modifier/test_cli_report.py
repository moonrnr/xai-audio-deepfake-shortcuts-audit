import numpy as np
import soundfile as sf
from report_helpers import SAMPLE_RATE, read_report, write_speech_like

from audio_modifier.cli import main
from audio_modifier.config import REPORT_COLUMNS


def test_cli_report_ok_and_error(tmp_path, capsys):
    input_path = write_speech_like(tmp_path / "in.flac")
    output_path = tmp_path / "out.flac"
    report_path = tmp_path / "report.csv"
    args = [str(input_path), str(output_path), "--identity", "--report", str(report_path)]

    assert main(args) == 0
    assert "row written" in capsys.readouterr().out
    assert main(args) == 1
    assert "already exists" in capsys.readouterr().err

    header, rows = read_report(report_path)
    assert header == REPORT_COLUMNS
    assert [row["status"] for row in rows] == ["ok", "error"]


def test_cli_report_stereo(tmp_path, capsys):
    input_path = tmp_path / "in.flac"
    sf.write(input_path, np.zeros((SAMPLE_RATE, 2), dtype=np.float32), SAMPLE_RATE)
    report_path = tmp_path / "report.csv"

    code = main(
        [str(input_path), str(tmp_path / "out.flac"), "--identity", "--report", str(report_path)]
    )

    assert code == 1
    assert not (tmp_path / "out.flac").exists()
    _, rows = read_report(report_path)
    assert rows[0]["status"] == "error"


def test_cli_report_different_header(tmp_path, capsys):
    """Different header: exit 1, one line on stderr, no audio file, report unchanged."""
    input_path = write_speech_like(tmp_path / "in.flac")
    report_path = tmp_path / "report.csv"
    report_path.write_text("a,b\n")

    code = main(
        [str(input_path), str(tmp_path / "out.flac"), "--identity", "--report", str(report_path)]
    )

    assert code == 1
    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert "different header" in error
    assert not (tmp_path / "out.flac").exists()
    assert report_path.read_text() == "a,b\n"


def test_cli_report_wrong_suffix(tmp_path, capsys):
    input_path = write_speech_like(tmp_path / "in.flac")

    code = main(
        [
            str(input_path),
            str(tmp_path / "out.flac"),
            "--identity",
            "--report",
            str(tmp_path / "r.txt"),
        ]
    )

    assert code == 1
    assert ".csv" in capsys.readouterr().err
    assert not (tmp_path / "out.flac").exists()
    assert not (tmp_path / "r.txt").exists()


def test_cli_help_explains_placeholders(capsys):
    try:
        main(["--help"])
    except SystemExit:
        pass
    assert "na_values" in capsys.readouterr().out
