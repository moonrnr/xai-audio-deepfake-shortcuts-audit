import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts" / "xai_maps" / "xai_progress.py"
spec = importlib.util.spec_from_file_location("xai_progress", PATH)
xai_progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xai_progress)

FOLDERS = {"ig": ["ig_200_zeros_main_original", "ig_200_noise_main_original"]}


def write_maps(model_dir, folder, file_ids):
    (model_dir / folder).mkdir(parents=True, exist_ok=True)
    for file_id in file_ids:
        (model_dir / folder / f"{file_id}.csv").write_text("hz\n")


def test_map_folders_sonics_has_two_grad_cam_maps():
    """Folders from the explainer settings: IG with 200 steps, SONICS with two Grad-CAM maps."""
    folders = xai_progress.map_folders("sonics_5s", ["ig", "grad_cam"], 200, "main", "original")
    assert folders == {
        "ig": ["ig_200_zeros_main_original", "ig_200_noise_main_original"],
        "grad_cam": ["grad_cam_time_main_original", "grad_cam_frequency_main_original"],
    }


def test_model_state_counts_only_finished_maps_of_the_list(tmp_path):
    """A .tmp file and a recording that is not in the list do not count; a recording counts as
    complete only with all its maps."""
    write_maps(tmp_path, FOLDERS["ig"][0], ["a", "b", "other"])
    write_maps(tmp_path, FOLDERS["ig"][1], ["a"])
    (tmp_path / FOLDERS["ig"][1] / "b.csv.tmp").write_text("hz\n")
    state = xai_progress.model_state(tmp_path, ["a", "b", "c"], FOLDERS)
    assert state["done"] == {"ig": 3}
    assert state["expected"] == {"ig": 6}
    assert (state["total"], state["complete"], state["complete_ids"]) == (3, 1, {"a"})


def test_mean_seconds_uses_this_run_and_else_the_earlier_runs():
    """IG ok rows of this run give the mean; the error row does not count; feature ablation has
    no row yet, so it keeps the value of the earlier runs."""
    rows = [
        {"method": "ig_200", "status": "ok", "seconds": "2.0"},
        {"method": "ig_200", "status": "ok", "seconds": "4.0"},
        {"method": "ig_200", "status": "error", "seconds": "99"},
    ]
    means = xai_progress.mean_seconds(rows, "aasist")
    assert means["ig"] == pytest.approx(3.0)
    assert means["feature_ablation"] == xai_progress.DEFAULT_SECONDS["aasist"]["feature_ablation"]


def test_estimate_seconds_maps_and_loading():
    """10 maps x 3 s + 4 maps x 0.5 s + 2 models to load."""
    seconds = xai_progress.estimate_seconds(
        {"ig": 10, "grad_cam": 4}, {"ig": 3, "grad_cam": 0.5}, 2
    )
    assert seconds == pytest.approx(32 + 2 * xai_progress.LOAD_SECONDS)


def test_open_errors_skips_maps_written_later(tmp_path):
    """An error whose map was written by a later start is not an error any more."""
    write_maps(tmp_path, "ig_200_noise_main_original", ["a"])
    base = {"model": "aasist", "background": "noise", "grid": "main", "mode": "original"}
    rows = [
        {**base, "file_id": "a", "map": "ig_200", "status": "error", "method": "ig_200"},
        {**base, "file_id": "b", "map": "ig_200", "status": "error", "method": "ig_200"},
        {**base, "file_id": "c", "map": "", "status": "error", "method": "setup"},
    ]
    errors = xai_progress.open_errors(rows, tmp_path, complete_ids={"a"})
    assert [row["file_id"] for row in errors] == ["b", "c"]


def test_duration_and_bar_text():
    assert xai_progress.duration_text(25 * 60 + 50) == "26 min"
    assert xai_progress.duration_text(7 * 3600 + 10 * 60) == "7 h 10 min"
    assert xai_progress.bar_text(1, 4) == "[" + "#" * 10 + "." * 30 + "]"
