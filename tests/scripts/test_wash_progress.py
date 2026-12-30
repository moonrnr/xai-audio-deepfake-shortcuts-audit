import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "scripts" / "wash_fine_tuning" / "wash_progress.py"
spec = importlib.util.spec_from_file_location("wash_progress", PATH)
wash_progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wash_progress)

PARTS = ["scores", "maps"]

RECORDINGS = [
    ("01_asvspoof_2019", "LA_E_1", "bonafide"),
    ("01_asvspoof_2019", "LA_E_2", "spoof"),
    ("04_in_the_wild", "7", "bonafide"),
]


def made_up_run(tmp_path, log_lines):
    """A list of 3 recordings, the Grad-CAM maps of LA_E_1 and LA_E_2, both IG maps of LA_E_1 (4
    of 9 maps), an IG error of LA_E_2, the run log of the script and the score file."""
    pd.DataFrame(RECORDINGS, columns=["dataset", "file_id", "label"]).assign(
        selection="random"
    ).to_csv(tmp_path / "list.csv", index=False)
    model_dir = tmp_path / "out" / "aasist_l"
    maps = {
        "grad_cam_main_original": ["LA_E_1", "LA_E_2"],
        "ig_200_zeros_main_original": ["LA_E_1"],
        "ig_200_noise_main_original": ["LA_E_1"],
    }
    for folder, file_ids in maps.items():
        (model_dir / folder).mkdir(parents=True)
        for file_id in file_ids:
            (model_dir / folder / f"{file_id}.csv").write_text("hz\n")
    log = [
        ("LA_E_1", "grad_cam", "", "ok", "", "0.02"),
        ("LA_E_1", "ig_200", "zeros", "ok", "", "4.0"),
        ("LA_E_1", "ig_200", "noise", "ok", "", "4.0"),
        ("LA_E_2", "grad_cam", "", "ok", "", "0.02"),
        ("LA_E_2", "ig_200", "zeros", "error", "RuntimeError: CUDA out of memory", "1.0"),
    ]
    pd.DataFrame(
        [
            {
                "model": "aasist_l",
                "file_id": f,
                "map": m,
                "method": m,
                "background": b,
                "grid": "main",
                "mode": "original",
                "status": s,
                "error": e,
                "seconds": t,
            }
            for f, m, b, s, e, t in log
        ]
    ).to_csv(model_dir / "aasist_l_explainer_log.csv", index=False)
    pd.DataFrame({"status": ["ok"] * 12}).to_csv(model_dir / "aasist_l_scores.csv", index=False)
    (tmp_path / "run.log").write_text("\n".join(log_lines) + "\n")
    return Namespace(
        recordings=tmp_path / "list.csv",
        parts=["scores", "maps"],
        maps=["grad_cam", "ig"],
        backgrounds=["zeros", "noise"],
        output_dir=tmp_path / "out",
        run_log=tmp_path / "run.log",
        limit=None,
        started=0.0,
        title="WASH STAGE 2",
        description="test",
        command_text="again",
    )


def test_run_phase_from_the_lines_of_this_start(tmp_path):
    """Only the lines after the last start line count."""
    old = ["=== 2026 UTC  start full run", "aasist_l loaded: x", "scores: written x"]
    path = tmp_path / "run.log"
    path.write_text("\n".join([*old, "=== 2026 UTC  start full run"]) + "\n")
    assert wash_progress.run_phase(wash_progress.start_lines(path), "aasist_l", PARTS) == "loading"
    assert wash_progress.run_phase(old[:2], "aasist_l", PARTS) == "scores"
    skipped = old[:2] + ["scores: x.csv is finished (1260 rows, all ok), skipped"]
    assert wash_progress.run_phase(skipped, "aasist_l", PARTS) == "maps"


def test_progress_screen_counts_per_dataset(tmp_path):
    """Maps per dataset and method, the recording now, the error whose map is still missing."""
    args = made_up_run(
        tmp_path, ["=== x UTC  start test", "aasist_l loaded: x", "scores: written x"]
    )
    lines = wash_progress.render_progress(wash_progress.collect(args), args, 1e9)
    text = "\n".join(lines)
    assert "4 of 9 maps (44%)" in text
    assert "Now:       recording 2 of 3: LA_E_2 (01_asvspoof_2019, random)" in text
    assert "Scores:    done (12 of 12 rows)" in text
    rows = [line.split() for line in lines if line[:2] in ("1.", "2.")]
    assert rows[0][1:] == ["01_asvspoof_2019", "1/2", "2/2", "2/4", "running"]
    assert rows[1][1:] == ["04_in_the_wild", "0/1", "0/1", "0/2", "waiting"]
    assert "aasist_l LA_E_2 ig_200 zeros: RuntimeError: CUDA out of memory" in text
    # time left: 1 Grad-CAM x 0.02 s (log mean) + 4 IG x 4.0 s (log mean of the ok rows) = 16 s
    assert "Time left: about 0 min" in text


def test_progress_screen_while_loading(tmp_path):
    args = made_up_run(tmp_path, ["=== x UTC  start test"])
    text = "\n".join(wash_progress.render_progress(wash_progress.collect(args), args, 1e9))
    # the scores of an earlier start are there, so the part scores will be skipped
    assert "Now:       loading the model" in text and "Scores:    done (12 of 12 rows)" in text


def test_summary_exit_code(tmp_path):
    """Not finished while a map is missing; the program's stop message is shown."""
    lines = ["=== x UTC  start test", "wash-fine-tuning: error: 2 files are missing"]
    args = made_up_run(tmp_path, lines)
    summary, finished = wash_progress.summary_lines(wash_progress.collect(args), args, 1e9)
    assert not finished
    assert "Not finished: 4 of 9 maps" in summary
    assert "Program stopped: wash-fine-tuning: error: 2 files are missing" in summary
    assert summary[-1] == "The same command computes the missing parts: again"


def test_time_left_uses_the_measured_seconds_of_ig(tmp_path):
    """The log calls IG "ig_200"; its rows "ok" replace the default 4.03 s of "ig"."""
    args = made_up_run(tmp_path, ["=== x UTC  start test"])
    means = wash_progress.collect(args)["means"]
    assert wash_progress.DEFAULT_SECONDS["ig"] != 4.0
    assert means["ig"] == 4.0 and means["grad_cam"] == 0.02
    assert "ig_200" not in means


def test_run_phase_without_the_part_scores():
    """Only maps: after the model is loaded the phase is "maps", no scores line is awaited."""
    lines = ["=== 2026 UTC  start full run", "aasist_l loaded: x"]
    assert wash_progress.run_phase(lines[:1], "aasist_l", ["maps"]) == "loading"
    assert wash_progress.run_phase(lines, "aasist_l", ["maps"]) == "maps"


def test_progress_screen_of_a_run_with_only_maps(tmp_path):
    """Only Grad-CAM, no scores: the screen shows the recording, not "computing the scores"."""
    args = made_up_run(tmp_path, ["=== x UTC  start test", "aasist_l loaded: x"])
    args.parts, args.maps = ["maps"], ["grad_cam"]
    text = "\n".join(wash_progress.render_progress(wash_progress.collect(args), args, 1e9))
    assert "2 of 3 maps (66%)" in text
    assert "Now:       recording 3 of 3: 7 (04_in_the_wild, random)" in text
    assert "Scores:    not computed in this run" in text
    summary, finished = wash_progress.summary_lines(wash_progress.collect(args), args, 1e9)
    assert not finished and not any(line.startswith("Scores:") for line in summary)


def test_map_folders_are_the_ones_of_run_03_and_follow_the_backgrounds():
    """Both backgrounds: the folders of xai_progress (run 03); only noise: one map per method."""
    methods = ["grad_cam", "ig", "feature_ablation"]
    both = wash_progress.program_folders(methods, ["zeros", "noise"])
    run_03 = sys.modules["xai_progress"].map_folders("aasist", methods, 200, "main", "original")
    assert both == run_03
    assert wash_progress.program_folders(methods, ["noise"]) == {
        "grad_cam": ["grad_cam_main_original"],
        "ig": ["ig_200_noise_main_original"],
        "feature_ablation": ["feature_ablation_noise_main_original"],
    }


def test_progress_screen_with_only_the_background_noise(tmp_path):
    """Stage 5: IG only with noise, 2 maps per recording (Grad-CAM, IG noise) = 6 maps."""
    args = made_up_run(tmp_path, ["=== x UTC  start test", "aasist_l loaded: x", "scores: written"])
    args.backgrounds = ["noise"]
    text = "\n".join(wash_progress.render_progress(wash_progress.collect(args), args, 1e9))
    assert "3 of 6 maps (50%)" in text
