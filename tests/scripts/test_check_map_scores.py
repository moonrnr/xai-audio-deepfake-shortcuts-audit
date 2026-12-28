import csv
import importlib.util
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "scripts" / "xai_maps"
sys.path.insert(0, str(FOLDER))  # check_map_scores imports xai_progress from its folder
spec = importlib.util.spec_from_file_location("check_map_scores", FOLDER / "check_map_scores.py")
check_map_scores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_map_scores)


def write_pairs(path):
    """aasist: LA_E_1 in two runs; sonics_5s: one song; one row of mode full."""
    rows = [
        ("aasist", "01_asvspoof_2019", "original", "trim_both", "LA_E_1", 5.0, -2.0),
        ("aasist", "01_asvspoof_2019", "original", "gain_-6", "LA_E_1", 5.0, 4.0),
        ("aasist", "01_asvspoof_2019", "full", "trim_both", "LA_E_1", 9.0, 9.0),
        ("sonics_5s", "05_sonics", "original", "lowpass_3000", "s1", 1.5, -3.0),
    ]
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["model", "dataset", "mode", "run", "file_id", "score_before", "score_after"]
        )
        writer.writerows(rows)


def test_expected_scores_before_for_identity_after_for_a_variant(tmp_path):
    """identity: score_before; trim_both / lowpass_3000: score_after of that run; mode original."""
    write_pairs(tmp_path / "pairs.csv")
    identity = check_map_scores.expected_scores([tmp_path / "pairs.csv"], {"aasist": "identity"})
    assert identity == {("aasist", "01_asvspoof_2019", "LA_E_1"): 5.0}
    variants = {"aasist": "trim_both", "sonics_5s": "lowpass_3000"}
    modified = check_map_scores.expected_scores([tmp_path / "pairs.csv"], variants)
    assert modified == {
        ("aasist", "01_asvspoof_2019", "LA_E_1"): -2.0,
        ("sonics_5s", "05_sonics", "s1"): -3.0,
    }


def test_compare_tolerance_and_missing():
    """Error rows do not count; a recording outside the tolerance and one not in 13b are found."""
    expected = {("aasist", "d", "a"): 1.0, ("aasist", "d", "b"): 2.0}
    base = {"model": "aasist", "dataset": "d", "status": "ok"}
    rows = [
        {**base, "file_id": "a", "score_recording": "1.0004"},
        {**base, "file_id": "a", "score_recording": "1.0002"},
        {**base, "file_id": "b", "score_recording": "2.01"},
        {**base, "file_id": "c", "score_recording": "3.0"},
        {**base, "file_id": "b", "score_recording": "", "status": "error"},
    ]
    result = check_map_scores.compare(rows, expected)
    assert result["recordings"] == 3
    assert [key[2] for key, *_ in result["outside"]] == ["b"]
    assert result["missing"] == [("aasist", "d", "c")]
    assert abs(result["largest"] - 0.01) < 1e-9


def test_expected_scores_of_the_mode_full(tmp_path):
    """--mode full takes only the rows of mode full (run 05: identity = score_before)."""
    path = tmp_path / "pairs.csv"
    write_pairs(path)
    scores = check_map_scores.expected_scores([path], {"aasist": "identity"}, "full")
    assert scores == {("aasist", "01_asvspoof_2019", "LA_E_1"): 9.0}
    original = check_map_scores.expected_scores([path], {"aasist": "identity"})
    assert original == {("aasist", "01_asvspoof_2019", "LA_E_1"): 5.0}
