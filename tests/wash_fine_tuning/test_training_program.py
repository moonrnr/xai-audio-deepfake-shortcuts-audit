"""Parts of the training program that need no torch: the order, the seeds, the settings, the
files of a run, the NaN rule, the train-only rule and the classes. The training itself is
checked on the pod (scripts/wash_fine_tuning/check_training.sh)."""

import json

import numpy as np
import pandas as pd
import pytest

from wash_fine_tuning.config import LABEL_INDEX
from wash_fine_tuning.training.epoch_batches import epoch_batches
from wash_fine_tuning.training.parse_training_arguments import (
    parse_training_arguments,
    run_settings,
)
from wash_fine_tuning.training.run_files import (
    append_steps,
    check_settings,
    keep_saved_epochs,
    run_paths,
    saved_epochs,
)
from wash_fine_tuning.training.step_seed import step_seed
from wash_fine_tuning.training.train_recordings import label_targets, train_recordings
from wash_fine_tuning.training.valid_mean import valid_mean

BASE = ["--recordings", "train.csv", "--run", "trial_1"]


def test_every_recording_once_per_epoch_also_the_last_smaller_batch():
    batches = epoch_batches(37, seed=0, epoch=1, batch_size=16)
    assert [len(batch) for batch in batches] == [16, 16, 5]
    assert sorted(np.concatenate(batches)) == list(range(37))


def test_the_order_depends_only_on_the_seed_and_the_epoch():
    first = np.concatenate(epoch_batches(100, seed=3, epoch=2, batch_size=16))
    again = np.concatenate(epoch_batches(100, seed=3, epoch=2, batch_size=16))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, np.concatenate(epoch_batches(100, 3, 3, 16)))
    assert not np.array_equal(first, np.concatenate(epoch_batches(100, 4, 2, 16)))


def test_step_seeds_differ():
    seeds = {
        step_seed(seed, epoch, step)
        for seed in (0, 1)
        for epoch in (1, 2, 10)
        for step in (1, 2, 323)
    }
    assert len(seeds) == 18 and min(seeds) >= 0


def test_a_map_without_importance_does_not_count_in_the_penalty():
    mean, empty_maps = valid_mean(np.array([0.2, 0.0, 0.4]), np.array([False, True, False]))
    assert mean == pytest.approx(0.3) and empty_maps == 1
    mean, empty_maps = valid_mean(np.array([0.0, 0.0]), np.array([True, True]))
    assert mean == 0 and empty_maps == 2


def a_list(tmp_path, subsets, labels=("bonafide", "spoof")):
    path = tmp_path / "list.csv"
    rows = [
        {
            "dataset": "01_asvspoof_2019",
            "subset": subset,
            "file_id": f"LA_T_{k}",
            "label": labels[k % 2],
        }
        for k, subset in enumerate(subsets)
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_only_recordings_of_the_subset_train(tmp_path):
    recordings = train_recordings(a_list(tmp_path, ["train"] * 6), limit=2)
    assert len(recordings) == 4  # the first 2 per label
    with pytest.raises(ValueError, match="only the subset train"):
        train_recordings(a_list(tmp_path, ["train", "dev"]), limit=None)


def test_classes_spoof_0_bona_fide_1_as_the_outputs_of_the_model():
    assert LABEL_INDEX == {"spoof": 0, "bonafide": 1}
    assert label_targets(["bonafide", "spoof", "spoof"]).tolist() == [1, 0, 0]


def test_epochs_must_be_given_and_are_a_setting():
    with pytest.raises(SystemExit):
        parse_training_arguments(BASE)
    args = parse_training_arguments([*BASE, "--epochs", "5", "--stop-after", "1"])
    settings = run_settings(args)
    assert settings["epochs"] == 5 and settings["strength"] == 0.0
    assert settings["batch_size"] == 16 and settings["learning_rate"] == 1e-5
    assert settings["batchnorm"] == "stored"
    assert "stop_after" not in settings and "models_dir" not in settings


def test_a_run_with_other_settings_stops(tmp_path):
    path = tmp_path / "trial_1" / "settings.json"
    settings = run_settings(parse_training_arguments([*BASE, "--epochs", "5"]))
    assert check_settings(path, settings, "0.4.0") is True
    assert json.loads(path.read_text())["settings"] == settings
    assert check_settings(path, settings, "0.4.1") is False  # the same settings continue
    other = run_settings(parse_training_arguments([*BASE, "--epochs", "6", "--strength", "1"]))
    with pytest.raises(ValueError, match="epochs, strength"):
        check_settings(path, other, "0.4.0")


def test_rows_of_an_epoch_without_a_saved_model_are_removed(tmp_path):
    paths = run_paths(tmp_path / "models", tmp_path / "results", "trial_1")
    paths["models"].mkdir(parents=True)
    for epoch in (1, 2):
        (paths["models"] / f"epoch_{epoch}.pt").write_bytes(b"")
    row = {"recordings": 16, "first_file_id": "LA_T_1", "cross_entropy": 0.1}
    row.update({"silence_share": None, "empty_maps": 0, "seconds": 0.2})
    for epoch in (1, 2, 3):  # epoch 3: rows written, model not saved
        append_steps(paths["steps"], [{**row, "epoch": epoch, "step": step} for step in (1, 2)])
    assert saved_epochs(paths["models"]) == [1, 2]
    assert keep_saved_epochs(paths["steps"], [1, 2]) == 2
    steps = pd.read_csv(paths["steps"], dtype={"first_file_id": str})
    assert steps["epoch"].tolist() == [1, 1, 2, 2]
    assert steps["first_file_id"].iloc[0] == "LA_T_1"
    (paths["models"] / "epoch_4.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="gap"):
        saved_epochs(paths["models"])
