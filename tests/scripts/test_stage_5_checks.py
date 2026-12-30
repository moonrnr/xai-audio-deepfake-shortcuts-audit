import importlib.util
import json
from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "scripts" / "wash_fine_tuning" / "stage_5_checks.py"
spec = importlib.util.spec_from_file_location("stage_5_checks", PATH)
stage_5_checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage_5_checks)


def made_up_runs(tmp_path, washed_strength=1.0, epochs=10):
    inside = {}
    for run, strength in (("washed", washed_strength), ("control", 0.0)):
        (tmp_path / "results" / run).mkdir(parents=True)
        settings = {"settings": {"strength": strength, "epochs": epochs}, "version": "0.5.1"}
        (tmp_path / "results" / run / "settings.json").write_text(json.dumps(settings))
        (tmp_path / "models" / run).mkdir(parents=True)
        for epoch in range(1, epochs + 1):
            path = tmp_path / "models" / run / f"epoch_{epoch}.pt"
            path.write_text("x")
            inside[path] = {"epoch": epoch, "strength": strength}
    return inside


def check(tmp_path, inside):
    return stage_5_checks.check_runs(
        tmp_path / "models", tmp_path / "results", [5, 10], read=lambda path: inside[path]
    )


def test_runs_right(tmp_path):
    assert check(tmp_path, made_up_runs(tmp_path)) == []


def test_runs_wrong_strength_too_few_epochs_wrong_file(tmp_path):
    inside = made_up_runs(tmp_path, washed_strength=0.1, epochs=6)
    problems = check(tmp_path, inside)
    assert "washed: strength 0.1, expected 1.0" in problems
    assert any("epoch_10.pt is missing" in p for p in problems)
    inside[tmp_path / "models" / "control" / "epoch_5.pt"]["epoch"] = 4
    assert any("control" in p and "holds epoch 4" in p for p in check(tmp_path, inside))


def loading_files(tmp_path, program_scores):
    ids = ["a", "b"]
    rows = [
        {"file_id": i, "version": v, "mode": m, "status": "ok", "score": s + (v != "identity")}
        for i, s in zip(ids, program_scores, strict=True)
        for v in ("identity", "trim_both")
        for m in ("original", "full")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "scores.csv", index=False)
    measured = [{"epoch": 0, "file_id": i, "score": 5.0} for i in ids]
    measured += [{"epoch": 10, "file_id": i, "score": 2.0} for i in ids]
    pd.DataFrame(measured).to_csv(tmp_path / "measured.csv", index=False)


def test_loading(tmp_path):
    loading_files(tmp_path, [2.0002, 2.0])
    assert (
        stage_5_checks.check_loading(tmp_path / "scores.csv", tmp_path / "measured.csv", 10, 2)
        == []
    )
    loading_files(tmp_path, [5.0, 5.0])  # the weights of the authors
    problems = stage_5_checks.check_loading(
        tmp_path / "scores.csv", tmp_path / "measured.csv", 10, 2
    )
    assert "the scores are the ones of the weights of the authors" in problems
    assert any("differ from epoch 10" in p for p in problems)
    assert stage_5_checks.check_loading(tmp_path / "scores.csv", tmp_path / "measured.csv", 10, 4)
