"""Parts of the penalty that need no torch: the step to the grid, the silent columns and the
share; the torch part (penalty_forward) is checked on the pod (scripts/wash_fine_tuning/
check_penalty.sh)."""

import numpy as np
import pytest

from main_study_explainer.config import SAMPLE_RATE_HZ
from main_study_explainer.grid.coarse_to_grid import coarse_to_grid
from main_study_explainer.grid.make_grid import make_grid
from notebook_utils.xai.column_overlap import column_overlap
from notebook_utils.xai.silence_share import silence_share
from notebook_utils.xai.speech_bound_times import speech_bound_times
from notebook_utils.xai.speech_intervals import speech_intervals
from wash_fine_tuning.training.equal_share import equal_share
from wash_fine_tuning.training.grid_matrices import grid_matrices
from wash_fine_tuning.training.map_silence_share import map_silence_share
from wash_fine_tuning.training.silent_columns import silent_columns

INPUT_SAMPLES = 64600
GRID = make_grid(INPUT_SAMPLES, "aasist", "main")
# edges like the ones of AASIST-L: 23 rows of sinc filters up to 7,692 Hz (unequal, as on the
# mel scale), 29 equal time steps over the input
HZ_EDGES = np.concatenate([[0.0], np.cumsum(np.linspace(150, 520, 23))])
HZ_EDGES = HZ_EDGES * 7692 / HZ_EDGES[-1]
S_EDGES = np.linspace(0, INPUT_SAMPLES / SAMPLE_RATE_HZ, 30)


def a_recording(seed, seconds, speech_from, speech_to):
    """Noise of -80 dB with a loud tone from speech_from to speech_to (seconds)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    waveform = 1e-4 * rng.standard_normal(t.size)
    speech = (t >= speech_from) & (t < speech_to)
    waveform[speech] += 0.5 * np.sin(2 * np.pi * 440 * t[speech])
    return waveform


def test_grid_matrices_give_coarse_to_grid():
    """The same values and the same empty cells as coarse_to_grid of the explainer."""
    rng = np.random.default_rng(0)
    matrices = grid_matrices(HZ_EDGES, S_EDGES, GRID)
    for _ in range(3):
        coarse = rng.normal(size=(23, 29))
        expected = coarse_to_grid(coarse, HZ_EDGES, S_EDGES, GRID)
        maps = matrices["rows"] @ coarse @ matrices["columns"].T
        empty = np.isnan(expected)
        assert empty.any()  # the band above 7,692 Hz
        assert np.array_equal(matrices["cells"] == 0, empty)
        np.testing.assert_allclose(maps[~empty], expected[~empty], rtol=1e-12, atol=1e-12)


def test_silent_columns_of_a_repeated_recording():
    """A recording of 1.5 s with speech from 0.5 to 1.0 s is repeated in the input of 4.04 s:
    the speech of every copy is not silence, the rest is."""
    waveform = a_recording(1, 1.5, 0.5, 1.0)
    silent = silent_columns(waveform, INPUT_SAMPLES, GRID)
    end_s = INPUT_SAMPLES / SAMPLE_RATE_HZ
    bounds = speech_bound_times(waveform, INPUT_SAMPLES)
    assert len(bounds["start"]) == 3  # copies at 0, 1.5 and 3.0 s
    speech = speech_intervals(bounds, end_s)
    s_edges = np.append(GRID["s_edges"][:-1], end_s)
    np.testing.assert_allclose(silent, 1 - column_overlap(s_edges, speech))
    assert silent.shape == (len(GRID["s_edges"]) - 1,)
    # the first column (0-0.1 s) is silence, the column 0.6-0.7 s and 2.1-2.2 s are speech
    assert silent[0] == pytest.approx(1.0)
    assert silent[6] == pytest.approx(0.0, abs=0.05)
    assert silent[21] == pytest.approx(0.0, abs=0.05)


def test_share_is_the_silence_share_of_the_notebooks():
    """map_silence_share (0-1) of a batch = silence_share (%) of every map on the grid / 100."""
    rng = np.random.default_rng(2)
    matrices = grid_matrices(HZ_EDGES, S_EDGES, GRID)
    waveforms = [a_recording(3, 1.2, 0.2, 0.9), a_recording(4, 5.0, 1.0, 3.5)]
    silent = np.stack([silent_columns(w, INPUT_SAMPLES, GRID) for w in waveforms])
    coarse = rng.normal(size=(2, 23, 29))
    result = map_silence_share(coarse, matrices, silent)
    end_s = INPUT_SAMPLES / SAMPLE_RATE_HZ
    s_edges = np.append(GRID["s_edges"][:-1], end_s)
    for k, waveform in enumerate(waveforms):
        grid_map = coarse_to_grid(coarse[k], HZ_EDGES, S_EDGES, GRID)
        speech = speech_intervals(speech_bound_times(waveform, INPUT_SAMPLES), end_s)
        expected = silence_share(grid_map, s_edges, speech) / 100
        assert result["shares"][k] == pytest.approx(expected, rel=1e-12)
        # the map on the grid, empty cells 0
        np.testing.assert_allclose(result["maps"][k], np.nan_to_num(grid_map), atol=1e-12)
    # one map without the batch dimension gives the same share
    single = map_silence_share(coarse[0], matrices, silent[0])
    assert single["shares"] == pytest.approx(result["shares"][0], rel=1e-12)


def test_a_map_without_importance_has_share_0_and_is_marked():
    """No division by zero: an empty map gets share 0 and empty = True, the others their share."""
    matrices = grid_matrices(HZ_EDGES, S_EDGES, GRID)
    coarse = np.random.default_rng(5).normal(size=(2, 23, 29))
    coarse[1] = 0.0
    silent = np.stack([silent_columns(a_recording(6, 2.0, 0.5, 1.5), INPUT_SAMPLES, GRID)] * 2)
    with np.errstate(divide="raise", invalid="raise"):
        result = map_silence_share(coarse, matrices, silent)
    assert result["empty"].tolist() == [False, True]
    assert result["shares"][1] == 0.0 and 0 < result["shares"][0] < 1


def test_gradients_stay_finite_with_one_empty_map():
    """With torch (skipped without it, e.g. on the Mac; run with uv run --with torch): in a batch
    with one map without importance, the penalty (valid_mean of map_silence_share) has finite
    gradients for every map, and the empty map gets the gradient 0."""
    torch = pytest.importorskip("torch")
    from wash_fine_tuning.training.valid_mean import valid_mean

    matrices = grid_matrices(HZ_EDGES, S_EDGES, GRID)
    values = np.random.default_rng(7).normal(size=(3, 23, 29))
    values[1] = 0.0
    coarse = torch.tensor(values, requires_grad=True)
    silent = np.stack([silent_columns(a_recording(8, 2.0, 0.5, 1.5), INPUT_SAMPLES, GRID)] * 3)
    result = map_silence_share(
        coarse,
        {name: torch.tensor(value) for name, value in matrices.items()},
        torch.tensor(silent),
    )
    penalty, empty_maps = valid_mean(result["shares"], result["empty"])
    penalty.backward()
    assert empty_maps == 1 and torch.isfinite(penalty)
    assert torch.isfinite(coarse.grad).all()
    assert torch.count_nonzero(coarse.grad[1]) == 0 and torch.count_nonzero(coarse.grad[0]) > 0


def test_equal_share_as_in_the_notebooks():
    """equal_share from the silent columns = 1 - column_overlap([0, end], speech) of mass_table
    (notebooks 19c and 19d), also for a repeated recording."""
    end_s = INPUT_SAMPLES / SAMPLE_RATE_HZ
    waveforms = [a_recording(9, 1.5, 0.5, 1.0), a_recording(10, 5.0, 0.73, 3.21)]
    silent = np.stack([silent_columns(w, INPUT_SAMPLES, GRID) for w in waveforms])
    shares = equal_share(silent, GRID, INPUT_SAMPLES)
    for k, waveform in enumerate(waveforms):
        speech = speech_intervals(speech_bound_times(waveform, INPUT_SAMPLES), end_s)
        expected = 1 - column_overlap([0.0, end_s], speech)[0]
        assert shares[k] == pytest.approx(expected, rel=1e-12)
    assert equal_share(silent[0], GRID, INPUT_SAMPLES) == pytest.approx(shares[0])
