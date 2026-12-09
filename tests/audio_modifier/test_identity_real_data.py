import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.audio_io.read_header import read_header
from audio_modifier.config import FEATURE_NAMES, NOT_MEASURED
from audio_modifier.modify_file import modify_file
from audio_modifier.modify_file_with_report import modify_file_with_report

REPO_ROOT = Path(__file__).resolve().parents[2]
# both files are listed in the stage 1 metadata (outputs/08_feature_table_output/metadata/)
ASVSPOOF_2019_FILE = (
    REPO_ROOT / "datasets/01_asvspoof_2019/LA/ASVspoof2019_LA_eval/flac/LA_E_5849185.flac"
)
IN_THE_WILD_FILE = REPO_ROOT / "datasets/04_in_the_wild/release_in_the_wild/0.wav"
# soundfile reads its header but cannot decode it ("flac decoder lost sync")
ASVSPOOF_2021_LA_FILE = (
    REPO_ROOT / "datasets/02_asvspoof_2021_la/ASVspoof2021_LA_eval/flac/LA_E_9381252.flac"
)


@pytest.mark.skipif(not ASVSPOOF_2019_FILE.exists(), reason="ASVspoof 2019 LA is not downloaded")
def test_identity_asvspoof_2019(tmp_path):
    output_path = tmp_path / "out.flac"
    modify_file(ASVSPOOF_2019_FILE, output_path, "identity")

    expected, _ = sf.read(ASVSPOOF_2019_FILE, dtype="int16")
    decoded, _ = sf.read(output_path, dtype="int16")
    assert sf.info(output_path).subtype == "PCM_16"
    assert np.array_equal(decoded, expected)


@pytest.mark.skipif(not IN_THE_WILD_FILE.exists(), reason="In-the-Wild is not downloaded")
def test_identity_in_the_wild(tmp_path):
    output_path = tmp_path / "out.wav"
    modify_file(IN_THE_WILD_FILE, output_path, "identity")

    expected, _ = sf.read(IN_THE_WILD_FILE, dtype="float32")
    decoded, _ = sf.read(output_path, dtype="float32")
    assert sf.info(output_path).subtype == "FLOAT"
    assert np.array_equal(decoded, expected)


@pytest.mark.skipif(not ASVSPOOF_2021_LA_FILE.exists(), reason="ASVspoof 2021 LA is not downloaded")
def test_identity_asvspoof_2021_la_lost_sync(tmp_path):
    """soundfile cannot decode this file, but reads its header; ffmpeg decodes it."""
    header = read_header(ASVSPOOF_2021_LA_FILE)
    assert (header["format"], header["subtype"], header["sample_rate_hz"]) == (
        "FLAC",
        "PCM_16",
        16000,
    )
    expected = decode_audio(ASVSPOOF_2021_LA_FILE)
    assert expected.size == header["frames"]

    output_path = tmp_path / "out.flac"
    modify_file(ASVSPOOF_2021_LA_FILE, output_path, "identity")

    assert sf.info(output_path).subtype == "PCM_16"
    assert np.array_equal(decode_audio(output_path), expected)


@pytest.mark.skipif(not ASVSPOOF_2019_FILE.exists(), reason="ASVspoof 2019 LA is not downloaded")
def test_identity_report_asvspoof_2019(tmp_path):
    """--identity --report on real data: every feature before == after."""
    row = modify_file_with_report(
        ASVSPOOF_2019_FILE, tmp_path / "out.flac", "identity", tmp_path / "report.csv"
    )

    assert row["status"] == "ok"
    for name in FEATURE_NAMES:
        assert row[f"{name}_before"] == row[f"{name}_after"] != NOT_MEASURED, name
    assert row["num_samples_before"] == "70284"


@pytest.mark.skipif(not ASVSPOOF_2019_FILE.exists(), reason="ASVspoof 2019 LA is not downloaded")
def test_gain_report_asvspoof_2019(tmp_path):
    """--gain -6 (original, FLAC 16-bit): loudness - 6 dB within the 16-bit tolerance (see
    test_change_gain.py), every other feature unchanged."""
    row = modify_file_with_report(
        ASVSPOOF_2019_FILE, tmp_path / "out.flac", "gain", tmp_path / "r.csv", {"gain_db": -6}
    )

    assert row["status"] == "ok"
    before = float(row["average_loudness_dbfs_before"])
    after = float(row["average_loudness_dbfs_after"])
    assert abs(after - before + 6) <= 20 * math.log10(1 + (1 / 65536) / 10 ** (after / 20))
    for name in FEATURE_NAMES:
        if name != "average_loudness_dbfs":
            assert row[f"{name}_after"] == row[f"{name}_before"], name


@pytest.mark.skipif(not ASVSPOOF_2019_FILE.exists(), reason="ASVspoof 2019 LA is not downloaded")
def test_trim_report_asvspoof_2019(tmp_path):
    """--trim start --keep 0: leading silence after 0 (within one hop), the number of samples
    and the duration go down by exactly the leading silence before, trailing silence
    unchanged; bandwidth 8000 Hz before and after."""
    row = modify_file_with_report(
        ASVSPOOF_2019_FILE,
        tmp_path / "out.flac",
        "trim",
        tmp_path / "r.csv",
        {"trim_position": "start", "trim_keep_s": 0},
    )

    assert row["status"] == "ok"
    leading = float(row["leading_silence_s_-30dB_before"])
    assert float(row["leading_silence_s_-30dB_after"]) <= 0.01
    removed = int(row["num_samples_before"]) - int(row["num_samples_after"])
    assert removed == round(leading * 16000) == 24160
    assert float(row["duration_s_after"]) == int(row["num_samples_after"]) / 16000
    assert row["trailing_silence_s_-30dB_after"] == row["trailing_silence_s_-30dB_before"]
    assert (row["bandwidth_hz_before"], row["bandwidth_hz_after"]) == ("8000.0", "8000.0")


@pytest.mark.skipif(not ASVSPOOF_2019_FILE.exists(), reason="ASVspoof 2019 LA is not downloaded")
def test_lowpass_report_asvspoof_2019(tmp_path):
    """--lowpass 3800 on this file (peak exactly at full scale, -1.0): the filter overshoots to
    1.0035, so the run stops with the clipping error. After --gain -1 (a separate run) the
    low-pass works: bandwidth after <= 3800 Hz + 3 steps, same number of samples."""
    row = modify_file_with_report(
        ASVSPOOF_2019_FILE,
        tmp_path / "out.flac",
        "lowpass",
        tmp_path / "r.csv",
        {"lowpass_hz": 3800},
    )
    assert row["status"] == "error"
    assert "largest absolute value 1.003" in row["error"]

    gained = tmp_path / "gain.flac"
    modify_file_with_report(ASVSPOOF_2019_FILE, gained, "gain", tmp_path / "r.csv", {"gain_db": -1})
    row = modify_file_with_report(
        gained, tmp_path / "low.flac", "lowpass", tmp_path / "r.csv", {"lowpass_hz": 3800}
    )
    assert row["status"] == "ok"
    assert row["bandwidth_hz_before"] == "8000.0"
    assert float(row["bandwidth_hz_after"]) <= 3800 + 3 * 40
    assert row["bandwidth_hz_after"] == "3720.0"
    assert row["num_samples_after"] == row["num_samples_before"] == "70284"
    for name in ["leading_silence_s_-30dB", "trailing_silence_s_-30dB", "duration_s"]:
        assert row[f"{name}_after"] == row[f"{name}_before"], name
    # the energy above 3800 Hz is removed: -20.013 -> -20.066 dBFS
    assert round(float(row["average_loudness_dbfs_before"]), 3) == -20.013
    assert round(float(row["average_loudness_dbfs_after"]), 3) == -20.066


@pytest.mark.skipif(not ASVSPOOF_2019_FILE.exists(), reason="ASVspoof 2019 LA is not downloaded")
def test_codec_report_asvspoof_2019(tmp_path):
    """--codec mp3 32 on LA_E_5849185 (70284 = 122 * 576 + 12 samples): the MP3 file adds 35
    samples at the end (70319); the run is ok and the report records it. AAC 48 keeps 70284."""
    report = tmp_path / "r.csv"
    for codec, name, samples in [("mp3", "out.mp3", 70319), ("aac", "out.m4a", 70284)]:
        row = modify_file_with_report(
            ASVSPOOF_2019_FILE,
            tmp_path / name,
            "codec",
            report,
            {"codec": codec, "bitrate_kbps": 32 if codec == "mp3" else 48},
        )
        assert row["status"] == "ok"
        assert (row["num_samples_before"], row["num_samples_after"]) == ("70284", str(samples))
        assert decode_audio(tmp_path / name).size == samples
