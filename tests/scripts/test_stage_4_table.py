import importlib.util
from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "scripts" / "wash_fine_tuning" / "stage_4_table.py"
spec = importlib.util.spec_from_file_location("stage_4_table", PATH)
stage_4_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage_4_table)


def test_all_rows_of_the_runs_one_below_the_other_never_the_dependence(tmp_path, capsys):
    for run, distance in (("trial_0.1", 6.8), ("batchnorm_updated_0.1", 6.5)):
        folder = tmp_path / run
        folder.mkdir()
        rows = [
            {"epoch": epoch, "eer_pct": 0.8, "score_distance": distance - epoch} for epoch in (0, 1)
        ]
        pd.DataFrame(rows).to_csv(folder / "measurements.csv", index=False)
        pd.DataFrame([{"epoch": 0, "eer_without_pct": 77.7}]).to_csv(
            folder / "dependence.csv", index=False
        )
    runs = ["trial_0.1", "batchnorm_updated_0.1", "trial_1"]
    table, missing = stage_4_table.measurement_table(tmp_path, runs)
    assert table["run"].tolist() == ["trial_0.1"] * 2 + ["batchnorm_updated_0.1"] * 2
    assert table["epoch"].tolist() == [0, 1, 0, 1] and missing == ["trial_1"]
    assert stage_4_table.main(["--results-dir", str(tmp_path), "--runs", *runs]) == 0
    text = capsys.readouterr().out
    assert "trial_1: no measurements.csv yet" in text
    assert "77.7" not in text and "eer_without" not in text
    assert "open it only after the penalty strength and the BatchNorm setting are chosen" in text
