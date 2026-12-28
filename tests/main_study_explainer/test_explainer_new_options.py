import numpy as np
import pytest

from main_study_explainer.config import BACKGROUNDS, METHODS, MODELS
from main_study_explainer.grid.cell_mask import cell_mask
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.methods.ig_map_name import ig_map_name
from main_study_explainer.parse_arguments import parse_arguments
from main_study_explainer.processing.map_jobs import map_jobs


@pytest.mark.parametrize(
    ("model_name", "cells"), [("aasist", 656), ("sonics_5s", 800), ("sonics_120s", 1920)]
)
def test_cell_mask_covers_every_bin_and_frame(model_name, cells):
    """Every bin and frame has a cell, there are rows x columns cells, the Nyquist bin (256) is
    in the last band and the last frame in the last column (nothing is dropped)."""
    grid = make_grid(MODELS[model_name]["input_samples"], model_name, "main")
    mask = cell_mask(grid)
    columns = len(grid["frame_edges"]) - 1
    assert mask.shape == (257, grid["frame_edges"][-1])
    assert np.array_equal(np.unique(mask), np.arange(cells))
    assert (mask[256] // columns == 15).all() and (mask[240] // columns == 15).all()
    assert (mask[:, -1] % columns == columns - 1).all()
    # one cell = the bins and frames of make_grid, e.g. the first cell 16 bins x 10 frames
    assert (mask == 0).sum() == 16 * (grid["frame_edges"][1] - grid["frame_edges"][0])


def test_ig_map_name_keeps_ig_for_50_steps():
    """50 steps = "ig" as in the pilot run; another number gets its own name."""
    assert ig_map_name(50) == "ig"
    assert ig_map_name(200) == "ig_200" and ig_map_name(500) == "ig_500"


def test_old_commands_give_the_same_methods_and_jobs():
    """The commands of the pilot give the same methods, backgrounds and jobs as before 0.4.0."""
    args = parse_arguments(["--model", "aasist", "--method", "all", "--background", "all"])
    assert args.methods == METHODS and args.backgrounds == BACKGROUNDS and args.ig_steps == 50
    assert parse_arguments(["--model", "aasist"]).methods == METHODS
    assert parse_arguments(["--model", "aasist", "--method", "ig"]).methods == ["ig"]
    assert map_jobs(args.methods, args.backgrounds, "sonics_5s", args.ig_steps) == [
        ("occlusion", "occlusion", "zeros"),
        ("occlusion", "occlusion", "noise"),
        ("ig", "ig", "zeros"),
        ("ig", "ig", "noise"),
        ("grad_cam", "grad_cam_time", None),
        ("grad_cam", "grad_cam_frequency", None),
    ]


def test_new_options_several_methods_and_ig_steps():
    """Several methods in one command, IG with its own name, and the wrong combinations stop
    with an error (exit code 2)."""
    args = parse_arguments(
        [
            "--model",
            "rawnet2",
            "--method",
            "feature_ablation",
            "ig",
            "grad_cam",
            "--ig-steps",
            "200",
        ]
    )
    assert args.methods == ["feature_ablation", "ig", "grad_cam"]
    assert map_jobs(args.methods, ["noise"], "rawnet2", args.ig_steps) == [
        ("feature_ablation", "feature_ablation", "noise"),
        ("ig", "ig_200", "noise"),
        ("grad_cam", "grad_cam", None),
    ]
    assert parse_arguments(["--model", "aasist", "--ig-steps", "500"]).ig_steps == 500
    for wrong in (
        ["--method", "all", "feature_ablation"],
        ["--method", "feature_ablation", "--ig-steps", "200"],
        ["--ig-steps", "0"],
        ["--check-stft", "--check-path"],
    ):
        with pytest.raises(SystemExit) as error:
            parse_arguments(["--model", "aasist", *wrong])
        assert error.value.code == 2
