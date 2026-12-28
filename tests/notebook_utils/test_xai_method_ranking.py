import numpy as np
import pandas as pd

from notebook_utils.xai.agreement_columns import agreement_columns
from notebook_utils.xai.agreement_range import agreement_range
from notebook_utils.xai.agreement_table import agreement_table
from notebook_utils.xai.map_text import map_text
from notebook_utils.xai.range_verdict import range_verdict
from notebook_utils.xai.ranking_table import ranking_table

WORDS = ("better", "not clear", "worse")


def test_map_text_as_in_16a():
    """The names of the maps in the tables and charts."""
    assert map_text("feature_ablation", "zeros") == "feature ablation – zeros"
    assert map_text("ig_200", "noise") == "IG – noise"
    assert map_text("grad_cam", "") == "Grad-CAM"


def test_agreement_range_of_the_same_values_is_zero_and_repeatable():
    """The same values as share and other give a difference of 0 in every draw; the same seed
    gives the same range."""
    rng = np.random.default_rng(0)
    share, size = rng.random(20), rng.random(20)
    assert agreement_range(share, size, share, n_draws=50) == (0.0, 0.0)
    assert agreement_range(share, size, n_draws=50) == agreement_range(share, size, n_draws=50)


def test_range_verdict_has_three_cases():
    """Whole range above 0, 0 inside, whole range below 0."""
    assert range_verdict(0.01, 0.3, WORDS) == "better"
    assert range_verdict(-0.1, 0.2, WORDS) == "not clear"
    assert range_verdict(-0.3, -0.01, WORDS) == "worse"


def made_up_table() -> pd.DataFrame:
    """One model, one label, 4 recordings, two maps: IG zeros has the same order as the size,
    Grad-CAM the opposite order; the silence length has the same order as the size."""
    size = [1.0, 2.0, 3.0, 4.0]
    rows = []
    for k in range(4):
        rows.append(("ig_200", "zeros", 10.0 * k, size[k]))
        rows.append(("grad_cam", "", 40.0 - 10 * k, size[k]))
    table = pd.DataFrame(rows, columns=["method", "background", "share", "size"])
    return table.assign(model="aasist", label="bonafide", equal_share=table["size"] * 5)


def test_agreement_table_compares_with_the_silence_length():
    """Agreement 1 and -1, the silence length 1, so the differences are 0 and -2."""
    agreements = agreement_table(made_up_table(), WORDS, n_draws=20)
    assert agreements["map"].tolist() == ["IG – zeros", "Grad-CAM"]
    assert np.allclose(agreements["agreement"], [1.0, -1.0])
    assert np.allclose(agreements["silence_agreement"], [1.0, 1.0])
    assert np.allclose(agreements["difference"], [0.0, -2.0])
    assert agreements["verdict"].iloc[1] == "worse"
    columns = agreement_columns(agreements, ["label"], ["aasist"])
    assert columns["map"].tolist() == ["silence length", "IG – zeros", "Grad-CAM"]


def test_ranking_table_orders_the_maps_and_adds_the_silence_length():
    """Highest mean agreement first; the silence length has no place; verdicts are counted."""
    agreements = agreement_table(made_up_table(), WORDS, n_draws=20)
    ranking = ranking_table(agreements, WORDS)
    assert ranking["map"].tolist() == ["IG – zeros", "silence length", "Grad-CAM"]
    assert ranking["place"].tolist()[0] == 1 and pd.isna(ranking["place"].iloc[1])
    assert ranking["place"].iloc[2] == 2
    assert ranking.loc[2, "worse"] == 1
