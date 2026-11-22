import pytest
from report_helpers import read_report
from trim_helpers import write_trim_signal

from audio_modifier.cli import main
from audio_modifier.config import NO_CHANGE, PARAMETER_COLUMNS


def run(tmp_path, *args):
    write_trim_signal(tmp_path / "in.flac")
    return main([str(tmp_path / "in.flac"), str(tmp_path / "out.flac"), *args])


@pytest.mark.parametrize(
    "args",
    [
        ["--identity", "--keep", "0.1"],
        ["--gain", "-6", "--trim-threshold-db", "-40"],
        ["--identity", "--trim-frame-ms", "25"],
        ["--identity", "--trim-hop-ms", "10"],
        ["--trim", "start", "--keep", "-0.1"],
        ["--trim", "start", "--keep", "nan"],
        ["--trim", "start", "--trim-frame-ms", "25.1"],
        ["--trim", "start", "--trim-threshold-db", "5"],
        ["--trim", "start", "--gain", "-6"],
        ["--trim", "middle"],
    ],
)
def test_cli_trim_argument_errors(tmp_path, capsys, args):
    """Wrong arguments: argparse error, exit code 2, no file."""
    with pytest.raises(SystemExit) as exit_info:
        run(tmp_path, *args)

    assert exit_info.value.code == 2
    assert "error" in capsys.readouterr().err
    assert not (tmp_path / "out.flac").exists()


def test_cli_trim(tmp_path, capsys):
    code = run(tmp_path, "--trim", "both", "--keep", "0.07")

    assert code == 0
    captured = capsys.readouterr()
    assert "(trim, flac16)" in captured.out
    assert "warning" not in captured.err


def test_cli_trim_warning(tmp_path, capsys):
    """No-op: one warning line per side on stderr, exit code 0."""
    code = run(tmp_path, "--trim", "both", "--keep", "0.5")

    assert code == 0
    err = capsys.readouterr().err.splitlines()
    assert err == [
        "audio-modifier: warning: no-op: leading silence 0.4 s <= keep 0.5 s",
        "audio-modifier: warning: no-op: trailing silence 0.2923125 s <= keep 0.5 s",
    ]


def test_cli_trim_report(tmp_path, capsys):
    """--trim both --keep 0.07 --report: five trim columns filled, the rest NO_CHANGE; a no-op
    run has its warning in the warnings column and on stderr."""
    report = tmp_path / "r.csv"
    assert run(tmp_path, "--trim", "both", "--keep", "0.07", "--report", str(report)) == 0
    code = main(
        [
            str(tmp_path / "in.flac"),
            str(tmp_path / "noop.flac"),
            "--trim",
            "start",
            "--keep",
            "1",
            "--report",
            str(report),
        ]
    )

    assert code == 0
    assert "warning: no-op: leading silence 0.4 s <= keep 1.0 s" in capsys.readouterr().err
    _, rows = read_report(report)
    first, second = rows
    assert [first[c] for c in PARAMETER_COLUMNS if c.startswith("trim_")] == [
        "both",
        "0.07",
        "-30.0",
        "25.0",
        "10.0",
    ]
    assert all(first[c] == NO_CHANGE for c in PARAMETER_COLUMNS if not c.startswith("trim_"))
    assert first["warnings"] == "NONE"
    assert second["warnings"] == "no-op: leading silence 0.4 s <= keep 1.0 s"
    assert second["trim_keep_s"] == "1.0"
