import json

import pytest

from wash_fine_tuning.config import MAP_JOBS, MODEL, WEIGHTS_FILE
from wash_fine_tuning.maps.map_jobs import map_jobs
from wash_fine_tuning.model.weights_fingerprint import weights_fingerprint
from wash_fine_tuning.output.check_weights_file import check_weights_file
from wash_fine_tuning.parse_arguments import parse_arguments

BASE = ["--recordings", "m.csv", "--output-dir", "o"]


def test_without_the_new_options_as_in_stages_1_to_3():
    args = parse_arguments([*BASE, "--parts", "maps", "--maps", "ig", "--raw-dir", "r"])
    assert args.weights is None and args.backgrounds == ["zeros", "noise"]
    all_maps = ["grad_cam", "ig", "feature_ablation"]
    assert map_jobs(all_maps, args.backgrounds) == [j for m in all_maps for j in MAP_JOBS[m]]


def test_weights_and_backgrounds():
    args = parse_arguments(
        [*BASE, "--parts", "scores", "maps", "--maps", "feature_ablation", "grad_cam"]
        + ["--raw-dir", "r", "--backgrounds", "noise", "--weights", "epoch_10.pt"]
    )
    assert args.weights == "epoch_10.pt" and args.backgrounds == ["noise"]
    assert map_jobs(args.maps, args.backgrounds) == [
        ("grad_cam", "grad_cam", None),
        ("feature_ablation", "feature_ablation", "noise"),
    ]
    for wrong in (
        ["--parts", "scores", "--backgrounds", "noise"],
        ["--parts", "maps", "--maps", "grad_cam", "--raw-dir", "r", "--backgrounds", "noise"],
        ["--parts", "maps", "--maps", "ig", "--raw-dir", "r", "--backgrounds", "ones"],
    ):
        with pytest.raises(SystemExit):
            parse_arguments([*BASE, *wrong])


def test_fingerprint(tmp_path):
    assert weights_fingerprint(None) == {"weights": "authors", "sha256": MODEL["weights_sha256"]}
    path = tmp_path / "epoch_10.pt"
    path.write_bytes(b"abc")
    sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert weights_fingerprint(path) == {"weights": str(path), "sha256": sha}


def saved(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    return weights_fingerprint(path)


def test_one_folder_belongs_to_one_set_of_weights(tmp_path):
    model_dir = tmp_path / "out" / "aasist_l"
    washed = saved(tmp_path, "washed.pt", b"washed")
    control = saved(tmp_path, "control.pt", b"control")
    # a new folder: written for a saved epoch, then the same weights go on, others stop
    assert check_weights_file(model_dir, washed) is True
    assert json.loads((model_dir / WEIGHTS_FILE).read_text())["sha256"] == washed["sha256"]
    (model_dir / "aasist_l_scores.csv").write_text("x\n")
    assert check_weights_file(model_dir, washed) is False
    for other in (control, weights_fingerprint(None)):
        with pytest.raises(ValueError, match="other weights"):
            check_weights_file(model_dir, other)
    assert json.loads((model_dir / WEIGHTS_FILE).read_text())["sha256"] == washed["sha256"]


def test_results_without_weights_file_belong_to_the_authors(tmp_path):
    """Stages 1-3 write no weights.json: --weights stops there, the authors go on, and nothing is
    written."""
    model_dir = tmp_path / "aasist_l"
    (model_dir / "grad_cam_main_original").mkdir(parents=True)
    with pytest.raises(ValueError, match="weights of the authors"):
        check_weights_file(model_dir, saved(tmp_path, "washed.pt", b"washed"))
    assert check_weights_file(model_dir, weights_fingerprint(None)) is False
    assert check_weights_file(tmp_path / "new" / "aasist_l", weights_fingerprint(None)) is False
    assert not (model_dir / WEIGHTS_FILE).exists() and not (tmp_path / "new").exists()
