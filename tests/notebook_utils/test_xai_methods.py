import numpy as np

from main_study_explainer.config import MODELS, SAMPLE_RATE_HZ
from notebook_utils.xai.chance_band import chance_band
from notebook_utils.xai.random_grid_map import random_grid_map


def test_random_grid_map_has_the_grid_of_the_model():
    """16 x 41 values in [0, 1) for aasist, edges from 0 to 8000 Hz and to the end of the input;
    the same text gives the same map, another text another map."""
    one = random_grid_map("aasist", "LA_E_8983191")
    assert one["values"].shape == (16, 41)
    assert one["values"].min() >= 0 and one["values"].max() < 1
    assert one["hz_edges"][[0, -1]].tolist() == [0.0, SAMPLE_RATE_HZ / 2]
    assert np.isclose(one["s_edges"][-1], MODELS["aasist"]["input_samples"] / SAMPLE_RATE_HZ)
    assert np.array_equal(one["values"], random_grid_map("aasist", "LA_E_8983191")["values"])
    assert not np.array_equal(one["values"], random_grid_map("aasist", "LA_E_8983191_0")["values"])


def test_chance_band_holds_0_and_is_wider_with_fewer_cells():
    """A band of random similarity lies around 0; 41 time steps give a wider band than the 656
    cells of the whole grid."""
    values = np.random.default_rng(0).standard_normal((16, 41))
    grid_low, grid_high = chance_band(values, "aasist", "x", n_maps=200)
    time_low, time_high = chance_band(values[:1], "aasist", "x", n_maps=200)
    assert grid_low < 0 < grid_high and time_low < 0 < time_high
    assert time_high - time_low > 2 * (grid_high - grid_low)


def test_chance_band_is_the_same_for_the_same_map():
    """The random maps have fixed texts, so a second call gives the same band."""
    values = np.arange(41.0).reshape(1, 41)
    assert chance_band(values, "rawnet2", "y", n_maps=50) == chance_band(
        values, "rawnet2", "y", n_maps=50
    )
