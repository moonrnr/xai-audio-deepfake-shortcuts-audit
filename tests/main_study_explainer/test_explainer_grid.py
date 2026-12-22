import numpy as np
import pytest

from main_study_explainer.background.make_background import make_background
from main_study_explainer.grid.cell_slices import cell_slices
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.grid.map_to_grid import map_to_grid
from main_study_explainer.grid.replace_cell import replace_cell
from main_study_explainer.spectrogram.compute_stft import compute_stft
from main_study_explainer.spectrogram.invert_stft import invert_stft


@pytest.mark.parametrize(
    "samples, model, grid_name, shape",
    [
        (64600, "aasist", "main", (16, 41)),
        (80000, "sonics_5s", "main", (16, 50)),
        (1920000, "sonics_120s", "main", (16, 120)),
        (64600, "aasist", "fine", (32, 81)),
        (1920000, "sonics_120s", "fine", (32, 240)),
    ],
)
def test_grid_shape_and_cover(samples, model, grid_name, shape):
    """The expected rows x columns; the cells cover every bin and frame exactly once."""
    grid = make_grid(samples, model, grid_name)
    rows, columns = len(grid["bin_edges"]) - 1, len(grid["frame_edges"]) - 1
    assert (rows, columns) == shape
    count = np.zeros((257, 1 + samples // 160), dtype=int)
    for row in range(rows):
        for column in range(columns):
            count[cell_slices(grid, row, column)] += 1
    assert (count == 1).all()


def test_grid_edges_main():
    """16 bins of 31.25 Hz per band (17 in the last), 10 frames per column (4 in the last)."""
    grid = make_grid(64600, "aasist", "main")
    assert grid["bin_edges"][:3] == [0, 16, 32] and grid["bin_edges"][-2:] == [240, 257]
    assert grid["frame_edges"][:3] == [0, 10, 20] and grid["frame_edges"][-2:] == [400, 404]
    assert grid["hz_edges"][:2] == [0.0, 500.0] and grid["hz_edges"][-1] == 8000.0
    assert grid["s_edges"][1] == pytest.approx(0.1) and grid["s_edges"][-1] == 64600 / 16000
    assert make_grid(80000, "sonics_5s", "main")["frame_edges"][-2:] == [490, 501]


def test_map_to_grid_keeps_the_sum():
    grid = make_grid(64600, "aasist", "main")
    values = np.random.default_rng(1).random((257, 404))
    result = map_to_grid(values, grid)
    assert result.shape == (16, 41)
    assert result.sum() == pytest.approx(values.sum())
    assert result[0, 0] == pytest.approx(values[:16, :10].sum())


def test_replace_cell_does_not_change_the_input():
    grid = make_grid(64600, "aasist", "main")
    stft = np.ones((257, 404), dtype=complex)
    result = replace_cell(stft, np.zeros_like(stft), grid, 15, 40)
    assert (stft == 1).all()
    assert (result[240:, 400:] == 0).all() and result.sum() == stft.size - 17 * 4


@pytest.mark.parametrize("kind", ["zeros", "noise"])
@pytest.mark.parametrize("grid_name", ["main", "fine"])
def test_replacing_all_cells_gives_the_background(kind, grid_name):
    waveform = np.random.default_rng(2).uniform(-0.5, 0.5, 30000).astype(np.float32)
    background = make_background(waveform, "original", "aasist", kind)
    grid = make_grid(64600, "aasist", grid_name)
    stft = compute_stft(waveform[np.arange(64600) % 30000])
    background_stft = compute_stft(background)
    for row in range(len(grid["bin_edges"]) - 1):
        for column in range(len(grid["frame_edges"]) - 1):
            stft = replace_cell(stft, background_stft, grid, row, column)
    assert np.max(np.abs(invert_stft(stft, 64600) - background)) < 1e-6
