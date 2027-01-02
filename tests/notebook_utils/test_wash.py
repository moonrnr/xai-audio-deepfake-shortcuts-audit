import math

import numpy as np
import pandas as pd
import pytest

from notebook_utils.wash.changed_table import changed_table
from notebook_utils.wash.count_row import count_row
from notebook_utils.wash.dependence_table import dependence_table
from notebook_utils.wash.in_recordings import in_recordings
from notebook_utils.wash.last_log_rows import last_log_rows
from notebook_utils.wash.map_difference import map_difference
from notebook_utils.wash.mass_summary import mass_summary
from notebook_utils.wash.old_scores_as_new import old_scores_as_new
from notebook_utils.wash.score_distance import score_distance
from notebook_utils.wash.score_pairs import score_pairs
from notebook_utils.wash.summary_values import summary_values
from notebook_utils.wash.times_table import times_table
from notebook_utils.wash.tolerance_row import tolerance_row


def made_up_scores():
    """Two bona fide and two spoof recordings in one mode, with and without silence."""
    rows = []
    with_silence = {"b1": 3.0, "b2": 1.0, "s1": -1.0, "s2": -3.0}
    without = {"b1": -2.0, "b2": 0.5, "s1": 0.5, "s2": -3.0}
    for version, values in (("identity", with_silence), ("trim_both", without)):
        for file_id, score in values.items():
            label = "bonafide" if file_id.startswith("b") else "spoof"
            rows.append(
                {
                    "model": "aasist_l",
                    "mode": "original",
                    "version": version,
                    "file_id": file_id,
                    "label": label,
                    "score": score,
                }
            )
    return pd.DataFrame(rows)


def test_score_distance_example():
    """The example of the notebook: means 2 and -2, both variances 2."""
    labels = ["bonafide", "bonafide", "spoof", "spoof"]
    assert score_distance([1, 3, -1, -3], labels) == pytest.approx(4 / math.sqrt(2))
    assert math.isnan(score_distance([1, -1], ["bonafide", "spoof"]))


def test_pairs_directions_and_changed_table():
    """Decision bona fide above 0; b1 goes to spoof, s1 to bona fide, the others keep theirs."""
    pairs = score_pairs(made_up_scores())
    assert pairs.set_index("file_id")["direction"].to_dict() == {
        "b1": "bona fide -> spoof",
        "b2": "no change",
        "s1": "spoof -> bona fide",
        "s2": "no change",
    }
    table = changed_table(pairs).set_index("label")
    assert table.loc["bonafide", ["changed", "bonafide_to_spoof", "no_change"]].tolist() == [
        1,
        1,
        1,
    ]
    assert table.loc["spoof", "changed_pct"] == 50.0


def test_dependence_table_in_percent():
    """EER in %: with silence the classes are separated (0 %), without they overlap."""
    row = dependence_table(score_pairs(made_up_scores())).iloc[0]
    assert row["eer_with_pct"] == 0.0
    assert row["eer_without_pct"] == 50.0
    assert row["mean_bonafide_with"] == 2.0 and row["mean_spoof_without"] == -1.25
    values = summary_values(score_pairs(made_up_scores()))
    assert values["measure"].tolist()[0] == "EER with silence [%]"


def test_old_scores_as_new(tmp_path):
    """Only identity and trim_both; the run becomes the version; score = bona fide - spoof."""
    path = tmp_path / "old.csv"
    pd.DataFrame(
        {
            "mode": ["original"] * 3,
            "run": ["identity", "trim_both", "gain_-6"],
            "file_id": ["LA_E_1"] * 3,
            "label": ["bonafide"] * 3,
            "status": ["ok"] * 3,
            "error": [None] * 3,
            "num_samples": [10] * 3,
            "score_bonafide": [2.0, 1.0, 0.0],
            "score_spoof": [-1.0, 0.5, 0.0],
        }
    ).to_csv(path, index=False)
    old = old_scores_as_new(path)
    assert old["version"].tolist() == ["identity", "trim_both"]
    assert old["score"].tolist() == [3.0, 0.5] and set(old["model"]) == {"aasist"}


def test_last_log_rows(tmp_path):
    """An error row followed by an ok row: only the last row counts."""
    path = tmp_path / "log.csv"
    pd.DataFrame(
        {
            "file_id": ["LA_E_1", "LA_E_1", "LA_E_2"],
            "status": ["error", "ok", "ok"],
            "raw_shape": ["", "23x29", "23x29"],
            "score_recording": [None, 1.0, 2.0],
        }
    ).to_csv(path, index=False)
    rows = last_log_rows(path)
    assert rows["status"].tolist() == ["ok", "ok"] and rows["raw_shape"].tolist() == ["23x29"] * 2


def test_map_difference():
    """Relative to the largest old cell; NaN places compared; another shape gives NaN."""
    old = np.array([[np.nan, 2.0], [-4.0, 1.0]])
    result = map_difference(old + np.array([[0, 0.04], [0, 0]]), old)
    assert result["difference_pct"] == pytest.approx(1.0) and result["same_empty"]
    assert not map_difference(np.ones((2, 2)), old)["same_empty"]
    assert math.isnan(map_difference(np.ones((3, 2)), old)["difference_pct"])


def test_mass_summary():
    """Mean, extremes and the number of maps below their equal share."""
    mass = pd.DataFrame(
        {
            "model": ["aasist_l"] * 3,
            "label": ["bonafide"] * 3,
            "mass_pct": [10.0, 20.0, 60.0],
            "equal_share_pct": [30.0, 30.0, 30.0],
        }
    )
    row = mass_summary(mass, ["model", "label"]).iloc[0]
    assert row["maps"] == 3 and row["mass_mean_pct"] == 30.0 and row["mass_median_pct"] == 20.0
    assert row["mass_max_pct"] == 60.0 and row["below_equal_share"] == 2


def test_times_table():
    """Mean, median, times Grad-CAM and hours for n maps."""
    times = pd.DataFrame(
        {
            "map": ["grad_cam", "grad_cam", "ig_20", "ig_20"],
            "background": [None, None, "zeros", "zeros"],
            "seconds": [0.1, 0.3, 1.0, 3.0],
        }
    )
    table = times_table(times, 3600)
    assert table["mean_s"].tolist() == pytest.approx([0.2, 2.0])
    assert table["times_grad_cam"].tolist() == pytest.approx([1.0, 10.0])
    assert table["hours_for_3600_maps"].tolist() == pytest.approx([0.2, 2.0])


def test_check_rows_of_step_1():
    """Counts: OK when equal; tolerance: OK when at most the limit, NaN is to look at."""
    assert count_row("map files", "aasist_l", 300, 300)["status"].iloc[0] == "OK"
    assert count_row("map files", "aasist_l", 300, 298)["status"].iloc[0] == "to look at"
    assert tolerance_row("difference", "aasist", 0.0005, 0.001)["status"].iloc[0] == "OK"
    assert tolerance_row("difference", "aasist", 0.002, 0.001)["status"].iloc[0] == "to look at"
    assert tolerance_row("difference", "aasist", float("nan"), 0.001)["found"].iloc[0] == (
        "nothing to compare"
    )


def test_plot_scores_with_without_takes_the_given_limits(tmp_path, monkeypatch):
    """Given limits are used for both axes of every panel; without them the range of the scores."""
    import matplotlib

    matplotlib.use("Agg")
    from notebook_utils.wash import plot_scores_with_without as plot_module

    figures = []
    monkeypatch.setattr(plot_module, "save_figure", lambda fig, path: figures.append(fig))
    pairs = score_pairs(made_up_scores())
    plot_module.plot_scores_with_without(pairs, "t", tmp_path / "a.png", limits=(-10.0, 10.0))
    plot_module.plot_scores_with_without(pairs, "t", tmp_path / "b.png")
    given, own = figures[0].axes[0], figures[1].axes[0]
    assert given.get_xlim() == given.get_ylim() == (-10.0, 10.0)
    assert own.get_xlim() == pytest.approx((-3.3, 3.3))


def test_in_recordings_uses_dataset_and_file_id():
    """The same file_id in another dataset is not a recording of the list; the index is kept."""
    recordings = pd.DataFrame({"dataset": ["a", "b"], "file_id": ["1", "2"]})
    table = pd.DataFrame(
        {"dataset": ["a", "b", "a", "c"], "file_id": ["1", "1", "2", "2"]}, index=[5, 6, 7, 8]
    )
    result = in_recordings(table, recordings)
    assert result.tolist() == [True, False, False, False]
    assert result.index.tolist() == [5, 6, 7, 8]


def test_plot_share_against_equal_one_point_per_recording(tmp_path, monkeypatch):
    """One point per recording (x = equal share, y = silence share), both axes 0-100 %."""
    import matplotlib

    matplotlib.use("Agg")
    from notebook_utils.wash import plot_share_against_equal as plot_module

    figures = []
    monkeypatch.setattr(plot_module, "save_figure", lambda fig, path: figures.append(fig))
    mass = pd.DataFrame(
        {
            "label": ["bonafide", "bonafide", "spoof"],
            "mass_pct": [20.0, 30.0, 5.0],
            "equal_share_pct": [40.0, 25.0, 10.0],
        }
    )
    plot_module.plot_share_against_equal(mass, "t", tmp_path / "a.png")
    ax = figures[0].axes[0]
    points = [collection.get_offsets().tolist() for collection in ax.collections]
    assert points == [[[40.0, 20.0], [25.0, 30.0]], [[10.0, 5.0]]]
    assert ax.get_xlim() == ax.get_ylim() == (0.0, 100.0)


def test_plot_guide_bars_one_bar_per_value_and_the_guide_line(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    from notebook_utils.wash import plot_guide_bars as plot_module

    figures = []
    monkeypatch.setattr(plot_module, "save_figure", lambda fig, path: figures.append(fig))
    eer = pd.Series([0.8, 1.3, 2.3], index=["epoch 0", "1", "10"])
    distance = pd.Series([6.8, 6.3, 4.9], index=["epoch 0", "1", "10"])
    plot_module.plot_guide_bars(
        {"EER [%]": (eer, 1.8), "score distance": (distance, 5.47)}, "t", tmp_path / "a.png", "k"
    )
    first, second = figures[0].axes
    assert [bar.get_height() for bar in first.patches] == [0.8, 1.3, 2.3]
    assert [tick.get_text() for tick in second.get_xticklabels()] == ["epoch 0", "1", "10"]
    assert first.lines[0].get_ydata()[0] == 1.8 and second.lines[0].get_ydata()[0] == 5.47
