import numpy as np
import pandas as pd

from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.write_map_csv import write_map_csv
from notebook_utils.xai.ablation_table import ablation_table
from notebook_utils.xai.read_path_check import read_path_check
from notebook_utils.xai.similarity_table import similarity_table

RECORDINGS = pd.DataFrame([{"dataset": "01_asvspoof_2019", "file_id": "X", "label": "bonafide"}])


def write_map(output_dir, map_name, values):
    """One small map of aasist, recording X, background zeros (2 bands x 2 time steps)."""
    path = map_path(output_dir, "aasist", map_name, "zeros", "main", "original", "X", ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_map_csv(path, values, [0, 4000, 8000], [0, 2, 4.0375])


def test_ablation_table_finds_the_difference_in_the_highest_band(tmp_path):
    """Only the highest band differs: the other cells give 0, the share of the band grows."""
    write_map(tmp_path / "pilot", "occlusion", np.array([[2.0, -1.0], [0.5, 0.5]]))
    write_map(tmp_path / "run", "feature_ablation", np.array([[2.0, -1.0], [0.5, 1.5]]))
    entry = ablation_table(RECORDINGS, ["aasist"], tmp_path / "pilot", tmp_path / "run", ["zeros"])
    entry = entry.iloc[0]
    assert entry["other_cells_max_diff"] == 0.0
    assert entry["top_band_max_diff"] == 1.0
    assert np.isnan(entry["last_column_max_diff"])
    assert entry["largest_diff_pct"] == 50.0
    assert entry["top_band_share_occlusion"] == 25.0
    assert entry["top_band_share_ablation"] == 40.0


def test_similarity_table_reads_the_second_map_from_another_folder(tmp_path):
    """second_dir: the second map comes from the other run; without it, from maps_dir."""
    values = np.array([[1.0, -3.0], [2.0, 0.5]])
    write_map(tmp_path / "pilot", "ig", values)
    write_map(tmp_path / "pilot", "ig_500", values[::-1])
    write_map(tmp_path / "run", "ig_500", -values)
    args = (RECORDINGS, ["aasist"], tmp_path / "pilot", "ig", "ig_500", ["zeros"])
    assert np.isclose(similarity_table(*args, second_dir=tmp_path / "run")["spearman"][0], 1.0)
    assert similarity_table(*args)["spearman"][0] < 1.0


def test_read_path_check_reads_the_file_id_as_text(tmp_path):
    """In-the-Wild ids are numbers: "0012" must stay "0012"; the model is added as a column."""
    folder = tmp_path / "01_aasist"
    folder.mkdir()
    pd.DataFrame(
        {
            "dataset": ["03_in_the_wild"] * 2,
            "file_id": ["0012"] * 2,
            "label": ["spoof"] * 2,
            "background": ["zeros"] * 2,
            "alpha": [0.0, 1.0],
            "score": [4.0, -9.0],
        }
    ).to_csv(folder / "aasist_check_path_original.csv", index=False)
    table = read_path_check(tmp_path, "aasist")
    assert table["file_id"].tolist() == ["0012", "0012"]
    assert table.columns[0] == "model" and set(table["model"]) == {"aasist"}
