from collections import Counter

import pytest

from main_study_runner.config import LOG_COLUMNS
from main_study_runner.log.build_log_row import build_log_row
from main_study_runner.log.format_summary import format_summary


def test_build_log_row_placeholders():
    values = dict.fromkeys(LOG_COLUMNS, "x")
    values.update(error=None, num_samples=None, seconds=0.25)

    row = build_log_row(values)

    assert list(row) == LOG_COLUMNS
    assert row["error"] == "NONE"
    assert row["num_samples"] == "NOT_MEASURED"
    assert row["seconds"] == "0.25"
    assert "runner_version" in row


def test_build_log_row_wrong_keys():
    with pytest.raises(ValueError, match="log columns"):
        build_log_row({"status": "ok"})


def test_format_summary():
    counts = {
        "05_sonics": {
            "modify": Counter(done=7, error=1),
            "decode": Counter(done=2, skipped=1),
        }
    }

    text = format_summary(counts, 7200)

    assert "05_sonics: modify 7 / 0 / 1 / 0, decode 2 / 1 / 0 / 0" in text
    assert text.endswith("Time: 7200 s (2.00 h)")
