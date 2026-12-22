import numpy as np

from main_study_explainer.grid.coarse_to_grid import coarse_to_grid
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.grid.mel_band_edges import mel_band_edges


def test_coarse_to_grid_two_axes_and_nan():
    """Middle of a grid cell -> its coarse cell; above the last coarse edge -> NaN."""
    grid = make_grid(64600, "aasist", "main")  # 16 x 41, columns of 0.1 s
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = coarse_to_grid(values, [0.0, 4000.0, 7692.0], [0.0, 2.0, 4.0375], grid)
    assert result.shape == (16, 41)
    assert result[0, 0] == 1.0 and result[0, 40] == 2.0  # 250 Hz; 0.05 s and 4.02 s
    assert result[8, 19] == 3.0 and result[8, 20] == 4.0  # 4250 Hz; 1.95 s and 2.05 s
    assert np.isnan(result[15]).all()  # 7750 Hz > 7692 Hz
    assert np.nansum(result) == np.nansum(result[:15])


def test_coarse_to_grid_one_axis():
    grid = make_grid(64600, "aasist", "main")
    time_only = coarse_to_grid(np.array([[5.0, 6.0]]), None, [0.0, 2.0, 4.0375], grid)
    assert time_only.shape == (1, 41) and time_only[0, 0] == 5.0 and time_only[0, 40] == 6.0
    frequency_only = coarse_to_grid(np.array([[7.0], [8.0]]), [0.0, 4000.0, 8000.0], None, grid)
    assert (
        frequency_only.shape == (16, 1) and frequency_only[:, 0].tolist() == [7.0] * 8 + [8.0] * 8
    )


def test_mel_band_edges():
    """128 bands touching each other, inside 20-8000 Hz, wider at high frequencies."""
    edges = mel_band_edges(20.0, 8000.0, 128)
    assert edges.shape == (129,)
    assert 20.0 < edges[0] and edges[-1] < 8000.0
    assert (np.diff(edges) > 0).all() and np.diff(edges)[-1] > np.diff(edges)[0]
