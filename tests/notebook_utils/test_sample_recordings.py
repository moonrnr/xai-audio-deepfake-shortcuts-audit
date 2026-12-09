import pandas as pd
import pytest

from notebook_utils.recordings.sample_recordings import sample_recordings

COLUMNS = "dataset,subset,file_id,path,label,attack_id,speaker_id,codec,transmission,source,"
COLUMNS += "vocoder,trim,fake_type"


def write_metadata(path, rows):
    """Write a tiny metadata CSV with the columns of notebook 08."""
    lines = [COLUMNS] + [
        f"set,eval,{file_id},audio/{file_id}.flac,{label},,,{codec},,,,,"
        for file_id, label, codec in rows
    ]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def metadata_dir(tmp_path):
    rows = [
        (f"F{i:02d}", "bonafide" if i % 2 else "spoof", "g722" if i % 3 else "opus")
        for i in range(30)
    ]
    write_metadata(tmp_path / "a.csv", rows)
    write_metadata(tmp_path / "b.csv", rows)
    return tmp_path


def test_rows_match_conditions(metadata_dir):
    """One row per plan entry, in plan order, each matching its conditions."""
    plan = [("a.csv", {"label": "bonafide", "codec": "g722"}), ("b.csv", {"label": "spoof"})]
    recordings = sample_recordings(metadata_dir, plan, random_state=42)
    assert isinstance(recordings, pd.DataFrame)
    assert len(recordings) == 2
    first, second = recordings.iloc[0], recordings.iloc[1]
    assert (first["label"], first["codec"]) == ("bonafide", "g722")
    assert second["label"] == "spoof"


def test_same_seed_same_rows(metadata_dir):
    """The same seed draws the same recordings; the draw does not depend on earlier calls."""
    plan = [("a.csv", {"label": "bonafide"}), ("b.csv", {})]
    first = sample_recordings(metadata_dir, plan, random_state=42)
    sample_recordings(metadata_dir, plan, random_state=7)
    second = sample_recordings(metadata_dir, plan, random_state=42)
    pd.testing.assert_frame_equal(first, second)


def test_no_matching_row(metadata_dir):
    """No row matches the conditions: pandas cannot draw one."""
    with pytest.raises(ValueError):
        sample_recordings(metadata_dir, [("a.csv", {"codec": "alaw"})], random_state=42)
