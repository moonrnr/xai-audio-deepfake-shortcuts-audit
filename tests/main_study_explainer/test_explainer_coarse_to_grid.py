import numpy as np

from main_study_explainer.grid.coarse_to_grid import coarse_to_grid
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.grid.mel_band_edges import mel_band_edges
from main_study_explainer.grid.raw_to_coarse import raw_to_coarse

GRID = make_grid(64600, "aasist", "main")  # 16 x 41: bands of 500 Hz, columns of 0.1 s


def test_coarse_to_grid_finer_raw_gives_the_mean():
    """8 raw bands of 250 Hz in 0-1000 Hz -> grid bands 0-500 and 500-1000 Hz = mean of 2."""
    values = np.arange(8.0)[:, None]
    edges = np.arange(9) * 125.0  # 0-1000 Hz in 8 bands of 125 Hz
    result = coarse_to_grid(values, edges, None, GRID)
    assert result.shape == (16, 1)
    assert result[0, 0] == np.mean([0, 1, 2, 3]) and result[1, 0] == np.mean([4, 5, 6, 7])
    assert np.isnan(result[2:]).all()  # above 1000 Hz nothing is covered


def test_coarse_to_grid_coarser_raw_weights_the_overlap():
    """Raw 0-0.139 s (a) and 0.139-0.278 s (b): grid cell 0.1-0.2 s = (0.039 a + 0.061 b) / 0.1."""
    values = np.array([[10.0, 20.0, 30.0]])
    result = coarse_to_grid(values, None, [0.0, 0.139, 0.278, GRID["s_edges"][-1]], GRID)
    assert result.shape == (1, 41)
    assert result[0, 0] == 10.0
    assert np.isclose(result[0, 1], (0.039 * 10 + 0.061 * 20) / 0.1)


def test_coarse_to_grid_constant_raw_gives_a_constant_grid():
    hz_edges = mel_band_edges(20.0, 8000.0, 23)
    s_edges = np.linspace(0, GRID["s_edges"][-1], 30)
    result = coarse_to_grid(np.full((23, 29), 2.5), hz_edges, s_edges, GRID)
    assert np.allclose(result[~np.isnan(result)], 2.5)


def test_coarse_to_grid_less_than_half_covered_is_nan():
    """Edges up to 7692 Hz: 7500-8000 Hz is covered by 38 % -> NaN, the other bands fully;
    edges up to 7750 Hz: exactly 50 % -> kept."""
    s_edges = [0.0, GRID["s_edges"][-1]]
    low = coarse_to_grid(np.ones((2, 1)), [0.0, 4000.0, 7692.0], s_edges, GRID)
    assert np.isnan(low[15]).all() and not np.isnan(low[:15]).any()
    half = coarse_to_grid(np.ones((2, 1)), [0.0, 4000.0, 7750.0], s_edges, GRID)
    assert not np.isnan(half).any()


def test_raw_to_coarse_shapes():
    """aasist keeps 2-D, wav2vec rows are averaged, 1-D gives time or frequency only."""
    samples = 64600
    aasist = raw_to_coarse({"raw": np.ones((23, 29)), "hz_edges": np.arange(24.0)}, samples)
    assert aasist[0].shape == (23, 29) and aasist[1].size == 24 and aasist[2].size == 30
    wav2vec = raw_to_coarse({"raw": np.arange(6.0).reshape(2, 3)}, samples)
    assert wav2vec[0].tolist() == [[1.5, 2.5, 3.5]] and wav2vec[1] is None
    frequency = raw_to_coarse({"raw": np.ones(128), "hz_edges": np.arange(129.0)}, samples)
    assert frequency[0].shape == (128, 1) and frequency[2] is None
    assert np.isclose(raw_to_coarse({"raw": np.ones(29)}, samples)[2][-1], samples / 16000)


def test_mel_band_edges():
    """128 bands touching each other, inside 20-8000 Hz, wider at high frequencies."""
    edges = mel_band_edges(20.0, 8000.0, 128)
    assert edges.shape == (129,)
    assert 20.0 < edges[0] and edges[-1] < 8000.0
    assert (np.diff(edges) > 0).all() and np.diff(edges)[-1] > np.diff(edges)[0]
