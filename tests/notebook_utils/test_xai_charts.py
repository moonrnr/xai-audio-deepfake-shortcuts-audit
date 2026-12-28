import numpy as np

from main_study_explainer.grid.cell_slices import cell_slices
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.spectrogram.compute_stft import compute_stft
from notebook_utils.xai.config import DB_RANGE
from notebook_utils.xai.hide_cell import hide_cell
from notebook_utils.xai.importance_shares import importance_shares
from notebook_utils.xai.silence_columns import silence_columns
from notebook_utils.xai.spectrogram_db import spectrogram_db
from notebook_utils.xai.strongest_cells import strongest_cells


def test_strongest_cells_sorts_by_absolute_value_and_skips_nan():
    """The largest absolute value comes first, with its sign; NaN cells are never chosen."""
    values = np.array([[0.5, -3.0], [np.nan, 2.0]])
    cells = strongest_cells(values, 5)
    assert cells["value"].tolist() == [-3.0, 2.0, 0.5]
    assert cells[["row", "column"]].values.tolist() == [[0, 1], [1, 1], [0, 0]]


def test_hide_cell_keeps_the_input_and_silences_the_cell():
    """With the input itself as background nothing changes; with zeros the cell gets very quiet,
    and a cell far away stays as it was."""
    model_input = np.random.default_rng(0).standard_normal(64600)
    same = hide_cell(model_input, model_input, "aasist", 3, 10)
    assert np.allclose(same, model_input, atol=1e-8)
    hidden = hide_cell(model_input, np.zeros(64600), "aasist", 3, 10)
    grid = make_grid(64600, "aasist", "main")
    power, before = np.abs(compute_stft(hidden)) ** 2, np.abs(compute_stft(model_input)) ** 2
    cell, far = cell_slices(grid, 3, 10), cell_slices(grid, 12, 30)
    assert power[cell].mean() < 0.2 * before[cell].mean()
    assert np.allclose(power[far], before[far], rtol=1e-6)


def test_importance_shares_sum_to_100_along_both_axes():
    """Shares of absolute values per column (time) and per row (frequency); NaN counts as 0."""
    values = np.array([[1.0, -3.0], [np.nan, 4.0]])
    assert np.allclose(importance_shares(values, "time"), [12.5, 87.5])
    assert np.allclose(importance_shares(values, "frequency"), [50.0, 50.0])
    assert np.allclose(importance_shares(np.zeros((2, 2)), "time"), [0.0, 0.0])


def test_silence_columns_uses_the_middle_of_every_step():
    """Steps outside every copy are silence; a cut copy without an end is speech to the end."""
    bounds = {"start": [0.25, 2.25], "end": [1.25], "repeat": [2.0]}
    silence = silence_columns([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], bounds)
    assert silence.tolist() == [False, False, False, True, False, False]


def test_spectrogram_db_with_reference_uses_its_loudest_value():
    """A quieter copy is 20 dB lower when the louder input is the reference."""
    model_input = np.random.default_rng(1).standard_normal(16000)
    own = spectrogram_db(model_input / 10)
    relative = spectrogram_db(model_input / 10, reference=model_input)
    assert np.isclose(own["values"].max(), 0.0)
    assert np.isclose(relative["values"].max(), -20.0)
    assert relative["values"].min() >= -DB_RANGE
