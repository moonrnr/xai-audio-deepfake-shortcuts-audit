import pandas as pd

from notebook_utils.xai.mode_ranking_table import mode_ranking_table
from notebook_utils.xai.mode_share_table import mode_share_table

MODELS = ["aasist", "rawnet2"]


def means(values: list[float], equal: float) -> pd.DataFrame:
    """A shortcut_means table of one label with two maps."""
    return pd.DataFrame(
        {"label": "all", "map": ["IG – zeros", "Grad-CAM"], "aasist": values[:2],
         "rawnet2": values[2:], "equal_share": equal, "recordings": 200}
    )  # fmt: skip


def test_mode_share_table_puts_both_modes_next_to_each_other():
    """One row per map and model, difference = full minus original, both equal shares."""
    table = mode_share_table(
        means([10, 20, 30, 40], 28.7), means([12, 18, 30, 45], 28.3), MODELS, ["label"]
    )
    assert table.columns.tolist() == [
        "label", "map", "model", "original", "full", "difference", "equal_original", "equal_full"
    ]  # fmt: skip
    assert table["model"].tolist() == ["aasist", "rawnet2", "aasist", "rawnet2"]
    assert table["map"].tolist() == ["IG – zeros", "IG – zeros", "Grad-CAM", "Grad-CAM"]
    assert table["difference"].tolist() == [2, 0, -2, 5]
    assert table["equal_original"].unique().tolist() == [28.7]
    assert table["equal_full"].unique().tolist() == [28.3]


def test_mode_ranking_table_keeps_the_silence_length_without_a_place():
    """The places of both modes; the silence length has no place; the order of the mode full."""
    original = pd.DataFrame(
        {"label": "spoof", "place": [None, 1, 2],
         "map": ["silence length", "IG – noise", "Grad-CAM"], "mean_agreement": [0.32, 0.31, 0.23]}
    )  # fmt: skip
    full = pd.DataFrame(
        {"label": "spoof", "place": [None, 1, 2],
         "map": ["silence length", "Grad-CAM", "IG – noise"], "mean_agreement": [0.45, 0.43, 0.32]}
    )  # fmt: skip
    table = mode_ranking_table(original, full)
    assert table["map"].tolist() == ["silence length", "Grad-CAM", "IG – noise"]
    assert table["place_original"].isna().tolist() == [True, False, False]
    assert table["place_original"].dropna().tolist() == [2, 1]
    assert table["place_full"].dropna().tolist() == [1, 2]
    assert table["mean_original"].tolist() == [0.32, 0.23, 0.31]
