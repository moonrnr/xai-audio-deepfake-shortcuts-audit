from concurrent.futures import ProcessPoolExecutor

import pytest
from report_helpers import read_report, write_speech_like

from audio_modifier.config import REPORT_COLUMNS
from audio_modifier.modify_file_with_report import modify_file_with_report
from audio_modifier.report.append_report_row import append_report_row
from audio_modifier.report.check_report_header import check_report_header

COLUMNS = ["a", "b", "c"]


def test_append_report_row_new_and_existing(tmp_path):
    """New report: header + one row; second row: header not repeated."""
    path = tmp_path / "out" / "report.csv"

    append_report_row(path, {"a": "1", "b": "x, y", "c": "3"}, COLUMNS)
    append_report_row(path, {"a": "4", "b": "5", "c": "6"}, COLUMNS)

    assert path.read_text() == 'a,b,c\n1,"x, y",3\n4,5,6\n'


def test_append_report_row_empty_file(tmp_path):
    path = tmp_path / "report.csv"
    path.write_text("")

    append_report_row(path, {"a": "1", "b": "2", "c": "3"}, COLUMNS)

    assert path.read_text() == "a,b,c\n1,2,3\n"


def test_append_report_row_different_header(tmp_path):
    path = tmp_path / "report.csv"
    path.write_text("a,b\n1,2\n")

    with pytest.raises(ValueError, match="different header"):
        append_report_row(path, {"a": "1", "b": "2", "c": "3"}, COLUMNS)
    assert path.read_text() == "a,b\n1,2\n"


@pytest.mark.parametrize(
    "row",
    [{"a": "1", "b": "2"}, {"a": "1", "b": "2", "c": "3", "d": "4"}, {"a": "1", "b": "", "c": "3"}],
)
def test_append_report_row_bad_row(tmp_path, row):
    with pytest.raises(ValueError):
        append_report_row(tmp_path / "report.csv", row, COLUMNS)
    assert not (tmp_path / "report.csv").exists()


def test_check_report_header(tmp_path):
    check_report_header(tmp_path / "missing.csv", COLUMNS)
    (tmp_path / "empty.csv").write_text("")
    check_report_header(tmp_path / "empty.csv", COLUMNS)
    (tmp_path / "same.csv").write_text("a,b,c\n1,2,3\n")
    check_report_header(tmp_path / "same.csv", COLUMNS)

    (tmp_path / "other.csv").write_text("a,c,b\n")
    with pytest.raises(ValueError, match="different header"):
        check_report_header(tmp_path / "other.csv", COLUMNS)
    with pytest.raises(ValueError, match=".csv"):
        check_report_header(tmp_path / "report.txt", COLUMNS)


def run_ten(args):
    """10 runs of one process into the shared report."""
    input_path, output_folder, report_path, worker = args
    for run in range(10):
        output_path = output_folder / f"out_{worker}_{run}.flac"
        modify_file_with_report(input_path, output_path, "identity", report_path)
    return worker


def test_parallel_runs_one_report(tmp_path):
    """8 processes x 10 runs into the same report: one header, exactly 80 complete rows."""
    input_path = write_speech_like(tmp_path / "in.flac", seconds=0.5)
    report_path = tmp_path / "report.csv"
    jobs = [(input_path, tmp_path / "out", report_path, worker) for worker in range(8)]

    with ProcessPoolExecutor(8) as executor:
        assert sorted(executor.map(run_ten, jobs)) == list(range(8))

    lines = report_path.read_text().splitlines()
    assert lines.count(",".join(REPORT_COLUMNS)) == 1
    header, rows = read_report(report_path)
    assert header == REPORT_COLUMNS
    assert len(rows) == 80
    assert {row["status"] for row in rows} == {"ok"}
    assert len({row["output_path"] for row in rows}) == 80
