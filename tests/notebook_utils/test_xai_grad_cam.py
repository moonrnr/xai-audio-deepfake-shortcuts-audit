import numpy as np
import pandas as pd

from main_study_explainer.grid.coarse_to_grid import coarse_to_grid
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.write_map_csv import write_map_csv
from notebook_utils.xai.abs_sum_to_shape import abs_sum_to_shape
from notebook_utils.xai.coarse_to_grid_middle import coarse_to_grid_middle
from notebook_utils.xai.grad_cam_similarity_table import grad_cam_similarity_table
from notebook_utils.xai.map_peaks import map_peaks
from notebook_utils.xai.rule_counts import rule_counts

GRID = make_grid(64600, "aasist", "main")
END_S = GRID["s_edges"][-1]


def test_abs_sum_to_shape_adds_absolute_values_over_the_missing_axis():
    values = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, np.nan]])
    assert abs_sum_to_shape(values, (1, 3)).tolist() == [[5.0, 7.0, 3.0]]
    assert abs_sum_to_shape(values, (2, 1)).tolist() == [[6.0], [9.0]]
    assert np.array_equal(abs_sum_to_shape(values, (2, 3)), np.abs(values), equal_nan=True)


def test_map_peaks_has_no_place_on_an_axis_with_one_cell():
    """A Grad-CAM map with only time has no frequency place, one with only frequency no time."""
    time_only = map_peaks(np.array([[1.0, -3.0, 2.0]]), [0, 8000], [0.0, 0.1, 0.2, 0.3])
    assert time_only["max_plus_s"] == 0.2 and time_only["max_minus_s"] == 0.1
    assert np.isnan(time_only["max_plus_hz"]) and np.isnan(time_only["max_minus_hz"])
    frequency_only = map_peaks(np.array([[1.0], [-3.0]]), [0, 500, 1000], [0.0, 4.0])
    assert frequency_only["max_minus_hz"] == 500 and np.isnan(frequency_only["max_minus_s"])


def test_old_rule_takes_the_middle_and_rule_counts_see_the_lost_values():
    """8 raw bands of 125 Hz under 2 grid bands: the old rule uses 2 of 8, the new rule all 8."""
    values = np.arange(8.0)[:, None]
    edges = np.arange(9) * 125.0
    old = coarse_to_grid_middle(values, edges, None, GRID)
    assert old[0, 0] == 2.0 and old[1, 0] == 6.0  # middles 250 Hz and 750 Hz
    rules = {
        "values": values,
        "hz_edges": edges,
        "s_edges": None,
        "grid": GRID,
        "old": old,
        "new": coarse_to_grid(values, edges, None, GRID),
    }
    (counts,) = rule_counts(rules)
    assert counts["axis"] == "frequency" and counts["raw_values"] == 8
    assert counts["old_rule_uses"] == 2 and counts["new_rule_uses"] == 8


def test_grad_cam_similarity_table_sums_occlusion_over_frequency(tmp_path):
    """Time-only Grad-CAM vs occlusion summed over its bands: the same order -> Spearman 1."""
    file_id = "X"
    occlusion = np.array([[1.0, -4.0, 2.0], [1.0, 1.0, -4.0]])  # absolute sums per column: 2, 5, 6
    for name, background, values, hz in (
        ("occlusion", "zeros", occlusion, [0, 4000, 8000]),
        ("grad_cam", None, np.array([[0.1, -0.5, 0.9]]), [0, 8000]),
    ):
        path = map_path(tmp_path, "rawnet2", name, background, "main", "original", file_id, ".csv")
        write_map_csv(path, values, hz, [0.0, 1.0, 2.0, END_S])
    recordings = pd.DataFrame([{"dataset": "01_asvspoof_2019", "file_id": file_id, "label": "x"}])
    table = grad_cam_similarity_table(recordings, ["rawnet2"], tmp_path, "grad_cam", ["zeros"])
    entry = table.iloc[0]
    assert entry["axis"] == "time" and entry["n_cells"] == 3
    assert np.isclose(entry["spearman"], 1.0)
