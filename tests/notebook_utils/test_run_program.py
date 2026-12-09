import csv

import numpy as np
import pandas as pd
import soundfile as sf

from notebook_utils.program.run_program import run_program


def test_run_program_identity(tmp_path):
    """--identity on a short WAV: ok row, output file, one report row; a second run replaces
    the output file and adds a second row."""
    rng = np.random.default_rng(0)
    (tmp_path / "audio").mkdir()
    sf.write(tmp_path / "audio" / "x.wav", 0.1 * rng.standard_normal(8000), 16000, "PCM_16")
    recording = pd.Series({"file_id": "x", "path": "audio/x.wav"})
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    report_path = tmp_path / "report.csv"

    for runs in (1, 2):
        row = run_program(
            recording,
            "identity",
            repo_root=tmp_path,
            output_dir=output_dir,
            report_path=report_path,
        )
        assert row["status"] == "ok"
        assert row["output_path"] == output_dir / "x_identity.wav"
        assert row["output_path"].exists()
        assert row["input_path"] == tmp_path / "audio" / "x.wav"
        with report_path.open(newline="") as handle:
            assert len(list(csv.DictReader(handle))) == runs
    assert np.array_equal(sf.read(row["output_path"])[0], sf.read(row["input_path"])[0])


def test_run_program_codec(tmp_path):
    """--codec: the output is the codec file itself (.m4a), written with format "original"."""
    rng = np.random.default_rng(0)
    (tmp_path / "audio").mkdir()
    sf.write(tmp_path / "audio" / "x.wav", 0.1 * rng.standard_normal(8000), 16000, "PCM_16")
    recording = pd.Series({"file_id": "x", "path": "audio/x.wav"})
    row = run_program(
        recording,
        "codec",
        {"codec": "aac", "bitrate_kbps": 48},
        repo_root=tmp_path,
        output_dir=tmp_path,
        report_path=tmp_path / "report.csv",
    )
    assert (row["status"], row["output_format"]) == ("ok", "aac")
    assert row["output_path"] == tmp_path / "x_codec_aac_48.m4a"
    assert row["output_path"].exists()


def mp3_recording(tmp_path):
    """A short MP3 in tmp_path/audio, written by the program itself (--codec mp3)."""
    rng = np.random.default_rng(0)
    (tmp_path / "audio").mkdir()
    sf.write(tmp_path / "x.wav", 0.1 * rng.standard_normal(8000), 16000, "PCM_16")
    row = run_program(
        pd.Series({"file_id": "x", "path": "x.wav"}),
        "codec",
        {"codec": "mp3", "bitrate_kbps": 32},
        repo_root=tmp_path,
        output_dir=tmp_path / "audio",
        report_path=tmp_path / "codec_report.csv",
    )
    return pd.Series({"file_id": "x", "path": row["output_path"].relative_to(tmp_path)})


def test_run_program_mp3_default_flac24(tmp_path):
    """Without output_format an MP3 input stays lossless: .flac with format flac24."""
    row = run_program(
        mp3_recording(tmp_path),
        "identity",
        repo_root=tmp_path,
        output_dir=tmp_path,
        report_path=tmp_path / "report.csv",
    )
    assert (row["status"], row["output_format"]) == ("ok", "flac24")
    assert row["output_path"] == tmp_path / "x_identity.flac"


def test_run_program_mp3_output_format(tmp_path):
    """A given output_format is used: "original" writes the MP3 input as MP3 again (with a
    warning), "wav-float" writes .wav."""
    recording = mp3_recording(tmp_path)
    expected = {
        "original": ("mp3", ".mp3", True),
        "wav-float": ("wav-float", ".wav", False),
    }
    for output_format, (resolved, suffix, warned) in expected.items():
        row = run_program(
            recording,
            "identity",
            repo_root=tmp_path,
            output_dir=tmp_path,
            report_path=tmp_path / "report.csv",
            output_format=output_format,
        )
        assert (row["status"], row["output_format"]) == ("ok", resolved)
        assert row["output_format_requested"] == output_format
        assert row["output_path"] == tmp_path / f"x_identity{suffix}"
        assert row["output_path"].exists()
        assert ("encoded as MP3 again" in row["warnings"]) == warned
