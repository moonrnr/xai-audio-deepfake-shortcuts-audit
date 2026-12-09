from pathlib import Path

import numpy as np

from notebook_utils.program.report_table import report_table


def test_report_table():
    """Placeholders become NaN, number columns numbers, text columns stay text."""
    rows = [
        {
            "input_path": Path("data/LA_E_1.flac"),
            "status": "ok",
            "warnings": "NONE",
            "gain_db": "-6.0",
            "trim_keep_s": "NO_CHANGE",
            "bandwidth_hz_after": "7800.0",
        },
        {
            "input_path": Path("data/song.mp3"),
            "status": "error",
            "warnings": "no-op: leading silence 0.01 s <= keep 0.07 s",
            "gain_db": "6.0",
            "trim_keep_s": "NO_CHANGE",
            "bandwidth_hz_after": "NOT_MEASURED",
        },
    ]
    columns = ["status", "warnings", "gain_db", "trim_keep_s", "bandwidth_hz_after"]
    table = report_table(rows, columns)

    assert list(table.columns) == ["file_id", *columns]
    assert list(table["file_id"]) == ["LA_E_1", "song"]
    assert list(table["status"]) == ["ok", "error"]
    assert np.isnan(table.loc[0, "warnings"])
    assert table.loc[1, "warnings"].startswith("no-op")
    assert list(table["gain_db"]) == [-6.0, 6.0]
    assert table["trim_keep_s"].isna().all()
    assert table.loc[0, "bandwidth_hz_after"] == 7800.0
    assert np.isnan(table.loc[1, "bandwidth_hz_after"])
