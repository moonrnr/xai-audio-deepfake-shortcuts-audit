import numpy as np
import pandas as pd

from main_study_explainer.config import LOG_COLUMNS
from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.write_map_csv import write_map_csv
from notebook_utils.xai.accuracy_table import accuracy_table
from notebook_utils.xai.similarity_table import similarity_table
from notebook_utils.xai.value_label import value_label

RECORDINGS = pd.DataFrame([{"dataset": "01_asvspoof_2019", "file_id": "X", "label": "bonafide"}])


def write_map(output_dir, map_name, values):
    """One small map of aasist, recording X, background zeros."""
    path = map_path(output_dir, "aasist", map_name, "zeros", "main", "original", "X", ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_map_csv(path, values, [0, 4000, 8000], [0, 2, 4.0375])


def test_accuracy_table_takes_the_log_and_checks_the_csv(tmp_path):
    """Score difference and error come from the log; map_sum_csv and abs_sum from the map."""
    write_map(tmp_path, "ig", np.array([[1.0, -0.5], [2.0, np.nan]]))
    log = {column: "" for column in LOG_COLUMNS} | {
        "dataset": "01_asvspoof_2019",
        "file_id": "X",
        "label": "bonafide",
        "map": "ig",
        "background": "zeros",
        "status": "ok",
        "score_recording": 9.0,
        "score_background": 6.0,
        "map_sum": 2.5,
        "convergence_delta": -0.5,
    }
    pd.DataFrame([log]).to_csv(tmp_path / "01_aasist" / "aasist_explainer_log.csv", index=False)
    table = accuracy_table(RECORDINGS, ["aasist"], tmp_path, "ig", ["zeros"])
    entry = table.iloc[0]
    assert entry["score_difference"] == 3.0
    assert entry["map_sum"] == entry["map_sum_csv"] == 2.5
    assert entry["error"] == -0.5 and entry["abs_sum"] == 3.5


def test_similarity_table_uses_absolute_values(tmp_path):
    """A map and its negative have the same importance everywhere: Spearman 1."""
    values = np.array([[1.0, -3.0], [2.0, 0.5]])
    write_map(tmp_path, "ig", values)
    write_map(tmp_path, "occlusion", -values)
    table = similarity_table(RECORDINGS, ["aasist"], tmp_path, "ig", "occlusion", ["zeros"])
    assert np.isclose(table["spearman"].iloc[0], 1.0)
    assert table["n_cells"].iloc[0] == 4


def test_value_label_uses_3_decimals_only_for_tiny_values():
    """2 decimals; 3 if 2 would read 0.00; a value that rounds to zero has no minus sign."""
    assert value_label(5.2736) == "5.27"
    assert value_label(-0.0051) == "-0.01"
    assert value_label(0.0049) == "0.005"
    assert value_label(-1e-6) == "0.000"
    assert value_label(0.0) == "0.000"
