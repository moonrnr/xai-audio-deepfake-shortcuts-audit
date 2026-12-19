import csv
import hashlib
import subprocess
from collections import Counter

import pytest

from main_study_scorer.config import SCORE_COLUMNS, UNKNOWN_COMMIT
from main_study_scorer.output.append_score_row import append_score_row
from main_study_scorer.output.build_score_row import build_score_row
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
    del incomplete["seconds"]
    with pytest.raises(ValueError, match="missing columns"):
        build_score_row(incomplete)
    with pytest.raises(ValueError, match="unknown columns"):
        build_score_row(values(decision="spoof"))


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
