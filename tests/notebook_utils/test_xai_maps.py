import numpy as np

from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.write_map_csv import write_map_csv
from notebook_utils.xai.colour_limit import colour_limit
from notebook_utils.xai.map_peaks import map_peaks
from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.spearman_maps import spearman_maps
from notebook_utils.xai.stft_edges import stft_edges


def test_stft_edges_are_clipped_and_pooled():
    """Edges lie half a bin or frame before the centres, inside 0-8000 Hz and the input
    (last frame 403 is centred at 4.030 s, so its edge is 4.035 s)."""
    hz_edges, s_edges = stft_edges(257, 404, 64600)
    assert len(hz_edges) == 258 and hz_edges[0] == 0 and hz_edges[-1] == 8000
    assert np.isclose(hz_edges[1], 15.625)
    assert len(s_edges) == 405 and s_edges[0] == 0 and np.isclose(s_edges[-1], 4.035)
    _, pooled = stft_edges(257, 404, 64600, frames_per_column=20)
    assert len(pooled) == 22 and np.isclose(pooled[1], 0.195)


def test_read_map_adds_the_closing_edges_and_keeps_nan(tmp_path):
    """The last edges are 8000 Hz and the end of the input; empty fields come back as NaN."""
    values = np.array([[1.0, np.nan], [2.0, 3.0]])
    path = map_path(tmp_path, "aasist", "grad_cam", None, "main", "original", "X", ".csv")
    write_map_csv(path, values, [0, 4000, 8000], [0, 2, 4.0375])
    result = read_map(tmp_path, "aasist", "grad_cam", None, "X")
    assert np.array_equal(result["values"], values, equal_nan=True)
    assert result["hz_edges"].tolist() == [0, 4000, 8000]
    assert np.allclose(result["s_edges"], [0, 2, 4.0375])


def test_colour_limit_uses_both_maps_and_ignores_nan():
    """The limit is the percentile of all absolute values together; all zeros gives 1."""
    first = np.array([[1.0, -2.0], [np.nan, 0.0]])
    second = np.array([[-4.0, 3.0]])
    assert colour_limit([first, second], percentile=100) == 4.0
    assert colour_limit([first, second], percentile=50) == 2.0
    assert colour_limit([np.zeros((2, 2)), np.full(3, np.nan)]) == 1.0


def test_map_peaks_gives_values_and_places():
    """Largest plus and minus value with the start in s and the lower edge in Hz."""
    values = np.array([[0.5, -3.0], [np.nan, 2.0]])
    peaks = map_peaks(values, [0, 500, 1000], [0, 0.1, 0.2])
    assert peaks == {
        "max_plus": 2.0,
        "max_plus_s": 0.1,
        "max_plus_hz": 500.0,
        "max_minus": -3.0,
        "max_minus_s": 0.1,
        "max_minus_hz": 0.0,
    }


def test_spearman_maps_ranks_and_skips_nan():
    """Same order = 1, reversed order = -1, cells with NaN are left out."""
    first = np.array([[1.0, 2.0], [3.0, np.nan]])
    assert np.isclose(spearman_maps(first, first * 10), 1.0)
    assert np.isclose(spearman_maps(first, np.array([[9.0, 5.0], [1.0, 100.0]])), -1.0)
    assert np.isnan(spearman_maps(np.array([1.0, np.nan]), np.array([1.0, 2.0])))
