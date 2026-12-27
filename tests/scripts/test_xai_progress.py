import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts" / "xai_maps" / "xai_progress.py"
spec = importlib.util.spec_from_file_location("xai_progress", PATH)
xai_progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xai_progress)

FOLDERS = {"ig": ["ig_200_zeros_main_original", "ig_200_noise_main_original"]}


def write_maps(model_dir, folder, file_ids):
    (model_dir / folder).mkdir(parents=True, exist_ok=True)
    for file_id in file_ids:
        (model_dir / folder / f"{file_id}.csv").write_text("hz\n")


def test_map_folders_sonics_has_two_grad_cam_maps():
    """Folders from the explainer settings: IG with 200 steps, SONICS with two Grad-CAM maps."""
    folders = xai_progress.map_folders("sonics_5s", ["ig", "grad_cam"], 200, "main", "original")
    assert folders == {
        "ig": ["ig_200_zeros_main_original", "ig_200_noise_main_original"],
        "grad_cam": ["grad_cam_time_main_original", "grad_cam_frequency_main_original"],
    }


def test_model_state_counts_only_finished_maps_of_the_list(tmp_path):
    """A .tmp file and a recording that is not in the list do not count; a recording counts as
    complete only with all its maps."""
    write_maps(tmp_path, FOLDERS["ig"][0], ["a", "b", "other"])
    write_maps(tmp_path, FOLDERS["ig"][1], ["a"])
    (tmp_path / FOLDERS["ig"][1] / "b.csv.tmp").write_text("hz\n")
    state = xai_progress.model_state(tmp_path, ["a", "b", "c"], FOLDERS)
    assert state["done"] == {"ig": 3}
    assert state["expected"] == {"ig": 6}
    assert (state["total"], state["complete"], state["complete_ids"]) == (3, 1, {"a"})


def test_mean_seconds_uses_this_run_and_else_the_earlier_runs():
    """IG ok rows of this run give the mean; the error row does not count; feature ablation has
    no row yet, so it keeps the value of the earlier runs."""
    rows = [
        {"method": "ig_200", "status": "ok", "seconds": "2.0"},
        {"method": "ig_200", "status": "ok", "seconds": "4.0"},
        {"method": "ig_200", "status": "error", "seconds": "99"},
    ]
    means = xai_progress.mean_seconds(rows, "aasist")
    assert means["ig"] == pytest.approx(3.0)
    assert means["feature_ablation"] == xai_progress.DEFAULT_SECONDS["aasist"]["feature_ablation"]


def test_estimate_seconds_maps_and_loading():
    """10 maps x 3 s + 4 maps x 0.5 s + 2 models to load."""
    seconds = xai_progress.estimate_seconds(
        {"ig": 10, "grad_cam": 4}, {"ig": 3, "grad_cam": 0.5}, 2
    )
    assert seconds == pytest.approx(32 + 2 * xai_progress.LOAD_SECONDS)


def test_open_errors_skips_maps_written_later(tmp_path):
    """An error whose map was written by a later start is not an error any more."""
    write_maps(tmp_path, "ig_200_noise_main_original", ["a"])
    base = {"model": "aasist", "background": "noise", "grid": "main", "mode": "original"}
    rows = [
        {**base, "file_id": "a", "map": "ig_200", "status": "error", "method": "ig_200"},
        {**base, "file_id": "b", "map": "ig_200", "status": "error", "method": "ig_200"},
        {**base, "file_id": "c", "map": "", "status": "error", "method": "setup"},
    ]
    errors = xai_progress.open_errors(rows, tmp_path, complete_ids={"a"})
    assert [row["file_id"] for row in errors] == ["b", "c"]


def test_duration_and_bar_text():
    assert xai_progress.duration_text(25 * 60 + 50) == "26 min"
    assert xai_progress.duration_text(7 * 3600 + 10 * 60) == "7 h 10 min"
    assert xai_progress.bar_text(1, 4) == "[" + "#" * 10 + "." * 30 + "]"


def test_model_variant_songs_and_speech():
    """SONICS reads the version of the songs, the speech models the version of the speech."""
    assert xai_progress.model_variant("sonics_120s", "trim_both", "lowpass_3000") == "lowpass_3000"
    assert xai_progress.model_variant("wav2vec_df", "trim_both", "lowpass_3000") == "trim_both"


def test_missing_wav_text_whole_folder_and_files(tmp_path):
    """A missing folder of a variant and single missing files are both named."""
    (tmp_path / "05_sonics" / "lowpass_3000").mkdir(parents=True)
    missing = [
        ("04_in_the_wild", "trim_both", tmp_path / "04_in_the_wild" / "trim_both" / "1.wav"),
        ("04_in_the_wild", "trim_both", tmp_path / "04_in_the_wild" / "trim_both" / "2.wav"),
        ("05_sonics", "lowpass_3000", tmp_path / "05_sonics" / "lowpass_3000" / "s.wav"),
    ]
    assert xai_progress.missing_wav_text(missing, tmp_path) == (
        f"Missing in {tmp_path}: 04_in_the_wild/trim_both (the whole folder), "
        "05_sonics/lowpass_3000 (1 file)."
    )


def model(name, done, expected, means, log_changed=100.0):
    """A made-up state of collect(): IG maps only, every recording has 2 maps."""
    return {
        "model": name,
        "total": expected // 2,
        "complete": done // 2,
        "done": {"ig": done},
        "expected": {"ig": expected},
        "means": {"ig": means},
        "errors": [],
        "log_changed": log_changed,
    }


def test_time_left_is_the_longer_track():
    """Track 1: 10 maps x 3 s + a model to load (4 maps x 0.5 s + 6 min) = 392 s; track 2:
    100 maps x 1 s = 100 s. The time left is 392 s (7 min), not the sum (492 s, 8 min)."""
    states = [
        model("aasist", 0, 10, 3.0),
        model("rawnet2", 0, 4, 0.5),
        model("wav2vec_la", 0, 100, 1.0),
    ]
    assert xai_progress.track_seconds(states[:2], 0, False) == pytest.approx(392)
    assert xai_progress.track_seconds(states[2:], 0, False) == pytest.approx(100)
    infos = [
        {"model": "aasist", "model_started": 50.0, "ended": [], "finished": False},
        {"model": "wav2vec_la", "model_started": 50.0, "ended": [], "finished": False},
    ]
    lines = xai_progress.render_tracks(
        states, [["aasist", "rawnet2"], ["wav2vec_la"]], infos, 200.0
    )
    assert any(line.startswith("Time left: about 7 min,") for line in lines)
    assert "Track 1:   aasist, recording 1 of 5" in lines
    rows = {line.split()[1]: line.split()[-1] for line in lines if line[:2] in ("1.", "2.", "3.")}
    assert rows == {"aasist": "running", "rawnet2": "waiting", "wav2vec_la": "running"}


def test_mean_seconds_from_the_earlier_run():
    """IG from this run, feature ablation from run 03, Grad-CAM from the values in the file."""
    this_run = [{"method": "ig_200", "status": "ok", "seconds": "8.0"}]
    run_03 = [
        {"method": "ig_200", "status": "ok", "seconds": "2.0"},
        {"method": "feature_ablation", "status": "ok", "seconds": "5.0"},
    ]
    means = xai_progress.mean_seconds(this_run, "wav2vec_df", run_03)
    assert means["ig"] == pytest.approx(8.0)
    assert means["feature_ablation"] == pytest.approx(5.0)
    assert means["grad_cam"] == xai_progress.DEFAULT_SECONDS["wav2vec_df"]["grad_cam"]


def test_read_track_only_the_last_start(tmp_path):
    """The lines of an earlier start (here: "finished") do not count after "track 1 started"."""
    log = tmp_path / "04_xai_maps_track_1.log"
    log.write_text(
        "=== 2026-12-26 10:00:00 CET  track 1 started\n"
        "=== 2026-12-26 10:00:00 CET  track 1 finished\n"
        "main-study-explainer 0.5.0: aasist, 215 recordings, variant trim_both\n"
        "=== 2026-12-26 10:00:00 CET  track 1 started\n"
        "=== 2026-12-26 10:00:00 CET  model 3 of 6: wav2vec_la, start\n"
        "=== 2026-12-26 10:20:00 CET  model 3 of 6: wav2vec_la, end, exit code 1\n"
        "=== 2026-12-26 10:20:01 CET  model 1 of 6: aasist, start\n"
    )
    info = xai_progress.read_track(log)
    assert (info["model"], info["ended"], info["finished"]) == ("aasist", ["wav2vec_la"], False)


def test_rough_estimate_text_and_the_old_default():
    """Run 05 writes "rough estimate"; without the option the line is as in run 04."""
    states = [model("aasist", 0, 10, 3.0)]
    infos = [{"model": "aasist", "model_started": 50.0, "ended": [], "finished": False}]
    old = xai_progress.render_tracks(states, [["aasist"]], infos, 200.0)
    rough = xai_progress.render_tracks(
        states, [["aasist"]], infos, 200.0, estimate_text="rough estimate"
    )
    assert any(line.endswith("(estimate, the longer track)") for line in old)
    assert any(line.endswith("(rough estimate, the longer track)") for line in rough)


def test_gpu_peak_and_map_columns(tmp_path):
    """The largest MiB value of the GPU log (other lines left out); the columns of a map file."""
    assert xai_progress.gpu_peak(tmp_path / "none.log") is None
    log = tmp_path / "gpu.log"
    log.write_text("8000\nNo devices were found\n12500\n9000\n")
    assert xai_progress.gpu_peak(log) == 12500
    map_file = tmp_path / "map.csv"
    map_file.write_text("hz,0,0.1,0.2\n0,1,2,3\n")
    assert xai_progress.map_columns(map_file) == 3
    assert xai_progress.map_columns(tmp_path / "missing.csv") is None


def test_wav_frames_reads_a_float_wav_header(tmp_path):
    """The number of samples from the header of a 32-bit float WAV file."""
    import numpy as np
    import soundfile as sf

    path = tmp_path / "x.wav"
    sf.write(path, np.zeros(10784, dtype=np.float32), 16000, subtype="FLOAT")
    assert xai_progress.wav_frames(path) == 10784


def test_test_summary_finds_a_wrong_number_of_columns(tmp_path):
    """A recording of 0.674 s needs 7 columns; a map with 41 columns is a PROBLEM."""
    import argparse

    import numpy as np
    import soundfile as sf

    audio = tmp_path / "audio" / "04_in_the_wild" / "identity" / "395.wav"
    audio.parent.mkdir(parents=True)
    sf.write(audio, np.zeros(10784, dtype=np.float32), 16000, subtype="FLOAT")
    output = tmp_path / "maps" / "02_rawnet2"
    for folder, columns in (("grad_cam_main_full", 7), ("ig_200_zeros_main_full", 41)):
        (output / folder).mkdir(parents=True)
        header = ",".join(["hz"] + [str(k) for k in range(columns)])
        (output / folder / "395.csv").write_text(header + "\n")
    args = argparse.Namespace(
        audio_dir=tmp_path / "audio",
        output_dir=tmp_path / "maps",
        grid="main",
        mode="full",
        speech_variant="identity",
        methods=["ig", "grad_cam"],
        ig_steps=200,
    )
    state = {
        "model": "rawnet2",
        "done": {"ig": 1, "grad_cam": 1},
        "expected": {"ig": 2, "grad_cam": 1},
        "errors": [],
        "rows": [
            {
                "file_id": "395",
                "method": "grad_cam",
                "status": "ok",
                "raw_shape": "4",
                "seconds": "0.2",
            }
        ],
    }
    recordings = [{"dataset": "04_in_the_wild", "file_id": "395"}]
    lines, problems = xai_progress.test_summary_lines([state], recordings, args, 9000.0)
    text = "\n".join(lines)
    assert "395" in text and "(needed 7) PROBLEM; Grad-CAM raw 4" in text
    assert "ig_200_zeros_main_full: 41 columns PROBLEM" in text
    assert problems == 2  # one missing map and one wrong number of columns
    assert lines[-1] == "Largest GPU memory used (both tracks together): 9000 MiB"
