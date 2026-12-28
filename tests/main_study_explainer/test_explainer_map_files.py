import numpy as np

from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.read_map_csv import read_map_csv
from main_study_explainer.output.write_map_csv import write_map_csv


def test_map_csv_written_and_read_back(tmp_path):
    values = np.array([[0.5, -1.25, np.nan], [2.0, 3.0, 4.0]])
    path = tmp_path / "a" / "map.csv"
    write_map_csv(path, values, [0.0, 500.0, 1000.0], [0.0, 0.1, 0.2, 0.25])
    assert path.read_text().splitlines()[0] == "hz,0,0.1,0.2"
    assert path.read_text().splitlines()[1].endswith(",")  # NaN = empty field
    read_values, hz, starts = read_map_csv(path)
    np.testing.assert_array_equal(read_values, values)
    assert hz == [0.0, 500.0] and starts == [0.0, 0.1, 0.2]
    assert list(path.parent.iterdir()) == [path]  # no temporary file left


def test_map_path():
    path = map_path("out", "aasist", "occlusion", "noise", "main", "original", "6017", ".csv")
    assert path.as_posix() == "out/01_aasist/occlusion_noise_main_original/6017.csv"
    path = map_path("out", "sonics_5s", "grad_cam_time", None, "fine", "original", "x", ".npz")
    assert path.as_posix() == "out/05_sonics_5s/grad_cam_time_fine_original/x.npz"
