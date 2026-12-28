import pandas as pd
import pytest

from notebook_utils.xai.agreement_data import agreement_data
from notebook_utils.xai.agreement_example import agreement_example
from notebook_utils.xai.agreement_steps import agreement_steps


def joined(shares, silences, changes, method="feature_ablation", background="noise"):
    """A joined table of one dataset, label and model with one map."""
    n = len(shares)
    return pd.DataFrame(
        {"dataset": ["d"] * n, "label": ["bonafide"] * n, "model": ["aasist"] * n,
         "method": [method] * n, "background": [background] * n,
         "file_id": [f"f{i}" for i in range(n)], "share": shares, "equal_share": silences,
         "score_before": [0.0] * n, "score_after": changes, "score_change": changes}
    )  # fmt: skip


def test_equal_values_get_the_mean_of_their_places():
    data = agreement_data(joined([10.0, 30.0, 20.0], [5.0, 5.0, 9.0], [-3.0, 1.0, 2.0]))
    assert data["map"].tolist() == ["feature ablation – noise"] * 3
    assert data["size"].tolist() == [3.0, 1.0, 2.0]
    assert data["place_share"].tolist() == [1.0, 3.0, 2.0]
    assert data["place_silence_length"].tolist() == [1.5, 1.5, 3.0]
    assert data["place_size"].tolist() == [3.0, 1.0, 2.0]


def test_example_is_sorted_by_share_with_the_squared_difference():
    data = agreement_data(joined([10.0, 30.0, 20.0], [5.0, 5.0, 9.0], [-3.0, 1.0, 2.0]))
    example = agreement_example(data, "aasist", "d", "bonafide", "feature ablation – noise")
    assert example["file_id"].tolist() == ["f0", "f2", "f1"]
    assert example["difference"].tolist() == [-2.0, 0.0, 2.0]
    assert example["difference_squared"].tolist() == [4.0, 0.0, 4.0]


def test_steps_give_the_sum_and_the_agreement_of_the_formula():
    """No equal values: agreement = 1 - 6 x sum / (n x (n x n - 1)); silence length first."""
    silences, changes = [4.0, 3.0, 2.0, 1.0], [1.0, 3.0, 2.0, 4.0]
    table = pd.concat(
        [
            joined([1.0, 2.0, 3.0, 4.0], silences, changes),
            joined([4.0, 3.0, 2.0, 1.0], silences, changes, "grad_cam", ""),
        ]
    )
    steps = agreement_steps(agreement_data(table))
    assert steps["map"].tolist() == ["silence length", "feature ablation – noise", "Grad-CAM"]
    assert steps["recordings"].tolist() == [4, 4, 4]
    assert steps["sum_of_squared_differences"].tolist() == [18.0, 2.0, 18.0]
    expected = [1 - 6 * total / (4 * 15) for total in [18.0, 2.0, 18.0]]
    assert steps["agreement"].tolist() == pytest.approx(expected)
