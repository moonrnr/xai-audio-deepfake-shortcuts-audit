"""Parts of the measurement on dev_2000 that need no torch: the rows of measurements.csv and
dependence.csv, the dev-only rule and the restart rule. The measurement itself is checked on the
pod (scripts/wash_fine_tuning/check_measurement.sh)."""

import pandas as pd
import pytest

from wash_fine_tuning.config import DEPENDENCE_COLUMNS, MEASUREMENT_COLUMNS
from wash_fine_tuning.training.measurement_rows import measurement_rows
from wash_fine_tuning.training.parse_training_arguments import (
    parse_training_arguments,
    run_settings,
)
from wash_fine_tuning.training.run_files import (
    append_rows,
    keep_epochs,
    measured_epochs,
    run_paths,
)
from wash_fine_tuning.training.train_recordings import train_recordings


def made_up_values():
    """4 bona fide and 4 spoof recordings; without silence 2 bona fide and 1 spoof change."""
    labels = ["bonafide"] * 4 + ["spoof"] * 4
    with_silence = pd.DataFrame(
        {
            "file_id": [f"LA_D_{k}" for k in range(8)],
            "label": labels,
            "score": [3.0, 2.0, 1.0, -0.5, -1.0, -2.0, -3.0, -4.0],
            "silence_share": [0.4, 0.2, 0.0, 0.3, 0.1, 0.1, 0.2, 0.2],
            "empty": [False, False, True, False, False, False, False, False],
            "equal_share": [0.5, 0.4, 0.3, 0.6, 0.2, 0.1, 0.2, 0.3],
        }
    )
    without = with_silence[["file_id", "label"]].assign(
        score=[2.0, -1.0, -2.0, -0.5, 0.5, -2.0, -3.0, -4.0]
    )
    return with_silence, without


def test_rows_of_one_measurement():
    with_silence, without = made_up_values()
    rows = measurement_rows(3, with_silence, without)
    measurements, dependence = rows["measurements"], rows["dependence"]
    assert measurements["epoch"] == 3 and measurements["recordings"] == 8
    # the lowest bona fide score (-0.5) is above the highest spoof score (-1.0): EER 0
    assert measurements["eer_pct"] == pytest.approx(0.0)
    # the empty map (share 0) is left out: bona fide (0.4 + 0.2 + 0.3) / 3
    assert measurements["share_bonafide_pct"] == pytest.approx(30.0)
    assert measurements["share_spoof_pct"] == pytest.approx(15.0)
    # the equal share of all recordings, also of the one with the empty map
    assert measurements["equal_share_bonafide_pct"] == pytest.approx(45.0)
    assert measurements["equal_share_spoof_pct"] == pytest.approx(20.0)
    assert measurements["empty_maps"] == 1
    assert measurements["score_distance"] > 0
    # bona fide: 3.0 -> 2.0 stays, 2.0 -> -1.0 and 1.0 -> -2.0 change, -0.5 -> -0.5 stays spoof
    assert dependence["changed_bonafide"] == 2 and dependence["changed_bonafide_pct"] == 50.0
    # spoof: -1.0 -> 0.5 changes
    assert dependence["changed_spoof"] == 1 and dependence["changed_spoof_pct"] == 25.0
    assert dependence["eer_without_pct"] > 0
    assert set(measurements) | {"seconds"} == set(MEASUREMENT_COLUMNS)
    assert set(dependence) == set(DEPENDENCE_COLUMNS)
    # the dependence is not in the shown row
    assert not {"eer_without_pct", "changed_bonafide"} & set(measurements)


def test_only_recordings_of_the_subset_dev_are_measured(tmp_path):
    path = tmp_path / "list.csv"
    rows = [
        {"dataset": "01_asvspoof_2019", "subset": subset, "file_id": f"LA_{k}", "label": label}
        for k, (subset, label) in enumerate([("dev", "bonafide"), ("train", "spoof")])
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="only the subset dev"):
        train_recordings(path, None, "dev")
    pd.DataFrame(rows[:1]).to_csv(path, index=False)
    assert len(train_recordings(path, None, "dev")) == 1


def test_the_measurement_list_is_a_setting():
    base = ["--recordings", "t.csv", "--run", "r", "--epochs", "2"]
    assert run_settings(parse_training_arguments(base))["measure"] is None
    settings = run_settings(parse_training_arguments([*base, "--measure", "dev_2000.csv"]))
    assert settings["measure"] == "dev_2000.csv"


def test_restart_keeps_only_complete_measurements(tmp_path):
    """Epoch 2 was stopped after its first two files: its rows are removed from every file, and
    only epochs in dependence.csv count as measured."""
    paths = run_paths(tmp_path / "models", tmp_path / "results", "trial_1")
    with_silence, without = made_up_values()
    for epoch in (0, 1, 2):
        rows = measurement_rows(epoch, with_silence, without)
        rows["measurements"]["seconds"] = 1.0
        append_rows(
            paths["with_silence"],
            with_silence.assign(epoch=epoch).to_dict("records"),
            ["epoch", "file_id", "label", "score", "silence_share", "empty"],
        )
        append_rows(
            paths["without_silence"],
            without.assign(epoch=epoch).to_dict("records"),
            ["epoch", "file_id", "label", "score"],
        )
        if epoch < 2:
            append_rows(paths["measurements"], [rows["measurements"]], MEASUREMENT_COLUMNS)
            append_rows(paths["dependence"], [rows["dependence"]], DEPENDENCE_COLUMNS)
    measured = measured_epochs(paths["dependence"])
    assert measured == [0, 1]
    for name in ("with_silence", "without_silence", "measurements", "dependence"):
        keep_epochs(paths[name], measured)
    kept = pd.read_csv(paths["with_silence"], dtype={"file_id": str})
    assert sorted(set(kept["epoch"])) == [0, 1] and len(kept) == 16
    assert kept["file_id"].iloc[0] == "LA_D_0"
    assert measured_epochs(tmp_path / "missing.csv") == []


def test_a_measurement_list_with_one_class_stops_before_the_training(tmp_path, capsys):
    from wash_fine_tuning.training.training_cli import main

    def a_list(name, subset, labels):
        path = tmp_path / name
        rows = [
            {
                "dataset": "01_asvspoof_2019",
                "subset": subset,
                "file_id": f"{name}_{k}",
                "label": label,
            }
            for k, label in enumerate(labels)
        ]
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    train = a_list("train.csv", "train", ["bonafide", "spoof"])
    dev = a_list("dev.csv", "dev", ["bonafide", "bonafide"])
    code = main(
        [
            *("--recordings", str(train), "--run", "r", "--epochs", "1"),
            *("--measure", str(dev), "--models-dir", str(tmp_path / "m")),
            *("--results-dir", str(tmp_path / "r"), "--audio-dir", str(tmp_path)),
        ]
    )
    assert code == 1
    assert "the measurement needs bona fide and spoof" in capsys.readouterr().out
    assert not (tmp_path / "r").exists()  # nothing written
