import numpy as np

from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.maps.random_map import random_map


def test_random_map():
    grid = make_grid(64600, "aasist", "main")
    first = random_map(grid, "LA_E_8983191")
    assert first.shape == (16, 41)
    assert ((first >= 0) & (first < 1)).all()
    assert np.array_equal(first, random_map(grid, "LA_E_8983191"))
    assert not np.array_equal(first, random_map(grid, "LA_E_8889087"))
