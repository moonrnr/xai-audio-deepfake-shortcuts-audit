import csv
import hashlib
import subprocess
from collections import Counter

import pytest

from main_study_scorer.config import LOG_COLUMNS, SCORE_COLUMNS, UNKNOWN_COMMIT
from main_study_scorer.log.append_log_row import append_log_row
from main_study_scorer.log.build_log_row import build_log_row
from main_study_scorer.output.append_score_row import append_score_row
from main_study_scorer.output.build_score_row import build_score_row
from main_study_scorer.output.check_csv_header import check_csv_header
from main_study_scorer.output.format_summary import format_summary
from main_study_scorer.provenance.git_commit import git_commit
from main_study_scorer.provenance.sha256_file import sha256_file


def values(**changes):
    row = {column: f"v_{column}" for column in SCORE_COLUMNS}
    row.update({"status": "ok", "score_bonafide": 1.2345678901234567, "error": None})
    row.update(changes)
    return row


def test_build_score_row_order_and_text():
    """Columns in the order of SCORE_COLUMNS; scores keep every digit; None -> empty."""
    row = build_score_row(values())

    assert list(row) == SCORE_COLUMNS
    assert row["score_bonafide"] == "1.2345678901234567"
    assert row["error"] == ""


def test_build_score_row_missing_or_unknown_column_raises():
    incomplete = values()
    del incomplete["num_samples"]
    with pytest.raises(ValueError, match="missing columns"):
        build_score_row(incomplete)
    with pytest.raises(ValueError, match="unknown columns"):
        build_score_row(values(decision="spoof"))
    with pytest.raises(ValueError, match="unknown columns"):
        build_score_row(values(path="a.wav"))  # a column of version 0.1.0


def test_build_score_row_wrong_status_raises():
    with pytest.raises(ValueError, match="status"):
        build_score_row(values(status="crash"))


def test_append_score_row_header_once(tmp_path):
    path = tmp_path / "scores" / "aasist_01_asvspoof_2019.csv"

    append_score_row(path, build_score_row(values(file_id="A")))
    append_score_row(path, build_score_row(values(file_id="B")))

    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0] == SCORE_COLUMNS
    assert [row[SCORE_COLUMNS.index("file_id")] for row in rows[1:]] == ["A", "B"]


def test_append_score_row_other_header_raises(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("model,mode,path,status\n", encoding="utf-8")

    with pytest.raises(ValueError, match="header"):
        append_score_row(path, build_score_row(values()))


def test_score_columns():
    """The 9 columns of version 0.2.0, in this order."""
    assert SCORE_COLUMNS == [
        "mode",
        "run",
        "file_id",
        "label",
        "status",
        "error",
        "num_samples",
        "score_bonafide",
        "score_spoof",
    ]


def test_check_csv_header(tmp_path):
    """A missing or empty file and the right header pass; another header (e.g. the score file
    of version 0.1.0) raises."""
    check_csv_header(tmp_path / "missing.csv", SCORE_COLUMNS)
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    check_csv_header(empty, SCORE_COLUMNS)
    right = tmp_path / "right.csv"
    right.write_text(",".join(SCORE_COLUMNS) + "\n", encoding="utf-8")
    check_csv_header(right, SCORE_COLUMNS)
    old = tmp_path / "old.csv"
    old.write_text(
        "timestamp_utc,scorer_version,model,mode,dataset,run,file_id\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="another header"):
        check_csv_header(old, SCORE_COLUMNS)


def log_values(**changes):
    row = {column: f"v_{column}" for column in LOG_COLUMNS}
    row.update({"n_scored": 6600, "n_skipped": 0, "n_errors": 0, "cudnn_version": None})
    row.update(changes)
    return row


def test_build_log_row_order_and_text():
    row = build_log_row(log_values())

    assert list(row) == LOG_COLUMNS
    assert row["n_scored"] == "6600"
    assert row["cudnn_version"] == ""


def test_build_log_row_missing_or_unknown_column_raises():
    incomplete = log_values()
    del incomplete["determinism_check"]
    with pytest.raises(ValueError, match="missing columns"):
        build_log_row(incomplete)
    with pytest.raises(ValueError, match="unknown columns"):
        build_log_row(log_values(path="a.wav"))


def test_append_log_row_header_once_and_other_header(tmp_path):
    path = tmp_path / "scores" / "aasist_01_asvspoof_2019_scorer_log.csv"

    append_log_row(path, build_log_row(log_values(n_scored=10)))
    append_log_row(path, build_log_row(log_values(n_scored=0, n_skipped=10)))

    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0] == LOG_COLUMNS
    assert [row[LOG_COLUMNS.index("n_scored")] for row in rows[1:]] == ["10", "0"]
    other = tmp_path / "other_log.csv"
    other.write_text("started_utc,model\n", encoding="utf-8")
    with pytest.raises(ValueError, match="another header"):
        append_log_row(other, build_log_row(log_values()))


def test_sha256_file(tmp_path):
    path = tmp_path / "weights.pth"
    data = b"x" * (3 << 20)  # more than one block of 1 MB
    path.write_bytes(data)

    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def git(folder, *args):
    subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True)


def test_git_commit(tmp_path):
    """Commit of a clean repository; "-dirty" for a changed tracked file; an untracked file
    (e.g. __pycache__) does not count."""
    git(tmp_path, "init", "-q")
    (tmp_path / "model.py").write_text("a = 1\n")
    git(tmp_path, "add", "model.py")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "first")
    commit = subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    assert git_commit(tmp_path) == commit
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "model.pyc").write_bytes(b"x")
    assert git_commit(tmp_path) == commit
    (tmp_path / "model.py").write_text("a = 2\n")
    assert git_commit(tmp_path) == f"{commit}-dirty"


def test_git_commit_no_repository(tmp_path):
    folder = tmp_path / "no_git"
    folder.mkdir()

    assert git_commit(folder) == UNKNOWN_COMMIT


def test_format_summary():
    counts = {
        "01_asvspoof_2019": {
            "original": Counter(scored=3, skipped=1),
            "full": Counter(scored=2, error=2),
        }
    }

    text = format_summary(counts, 7200)

    assert text.splitlines() == [
        "Summary (scored / skipped / error):",
        "  01_asvspoof_2019: original 3 / 1 / 0, full 2 / 0 / 2",
        "Time: 7200 s (2.00 h)",
    ]
