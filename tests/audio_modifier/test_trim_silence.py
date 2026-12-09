import numpy as np
import pytest
import soundfile as sf
from trim_helpers import BODY, HOP_S, LEAD, SAMPLE_RATE, TRAIL, write_trim_signal

from audio_modifier.checks.normalize_params import normalize_params
from audio_modifier.config import NO_CHANGE, NOT_MEASURED, PARAMETER_COLUMNS
from audio_modifier.modifications.trim.find_trim_cuts import find_trim_cuts
from audio_modifier.modify_file import modify_file
from audio_modifier.modify_file_with_report import modify_file_with_report
from xai_audio_deepfake_shortcuts_audit.features.measure_loudness import measure_loudness
from xai_audio_deepfake_shortcuts_audit.features.measure_silence import measure_silence

LENGTH = LEAD + BODY + TRAIL
LEADING = "leading_silence_s_-30dB"
TRAILING = "trailing_silence_s_-30dB"
TRIM_DEFAULTS = {"trim_threshold_db": -30.0, "trim_frame_ms": 25.0, "trim_hop_ms": 10.0}


def trim(tmp_path, position, keep, name="in.flac", output="out.flac", **kwargs):
    """Write the signal, run --trim with a report, return (input samples, report row)."""
    samples = write_trim_signal(tmp_path / name, **kwargs)
    row = modify_file_with_report(
        tmp_path / name,
        tmp_path / output,
        "trim",
        tmp_path / "r.csv",
        {"trim_position": position, "trim_keep_s": keep},
    )
    return samples, row


def test_cuts_match_stage_2_silence():
    """The cut positions come from the same detection as measure_silence (stage 2)."""
    from trim_helpers import make_trim_signal

    waveform = make_trim_signal().astype(np.float32) / 32768
    cuts = find_trim_cuts(waveform, SAMPLE_RATE, "both", 0.0, **TRIM_DEFAULTS)
    silence = measure_silence(waveform, SAMPLE_RATE, -30.0, 25.0, 10.0)

    assert (cuts["cut_start"], cuts["cut_end"]) == (6400, 22560)
    assert cuts["cut_start"] / SAMPLE_RATE == silence[LEADING]
    assert (LENGTH - cuts["cut_end"]) / SAMPLE_RATE == silence[TRAILING]
    assert cuts["warnings"] == []


@pytest.mark.parametrize(
    ("keep", "cut_start", "cut_end"),
    [(0.0, 6400, 22560), (0.07, 5280, 23680), (0.0123, 6203, 22757)],
)
@pytest.mark.parametrize(
    ("name", "subtype", "output", "output_format", "dtype"),
    [
        ("in.flac", "PCM_16", "out.flac", "original", "int16"),
        ("in.wav", "FLOAT", "out.wav", "original", "float32"),
        ("in.flac", "PCM_16", "out.wav", "wav-float", "float32"),
    ],
)
def test_output_is_input_slice(
    tmp_path, keep, cut_start, cut_end, name, subtype, output, output_format, dtype
):
    """The output samples are exactly input[cut_start:cut_end] (keep = round(keep * 16000)
    samples of silence on each side), bit-exact."""
    write_trim_signal(tmp_path / name, subtype=subtype)

    modify_file(
        tmp_path / name,
        tmp_path / output,
        "trim",
        {"trim_position": "both", "trim_keep_s": keep},
        output_format,
    )

    original, _ = sf.read(tmp_path / name, dtype=dtype)
    trimmed, _ = sf.read(tmp_path / output, dtype=dtype)
    assert np.array_equal(trimmed, original[cut_start:cut_end])


@pytest.mark.parametrize("noise_dbfs", [None, -50.0])
@pytest.mark.parametrize("keep", [0.0, 0.07, 0.0123, 0.35])
@pytest.mark.parametrize("position", ["start", "end", "both"])
def test_measured_silence_after_trim(tmp_path, noise_dbfs, keep, position):
    """Silence after = min(before, keep) within one hop on each trimmed side. The other side
    keeps its samples; its measured silence is exactly the same, except when only the start
    is trimmed at a position that is not a multiple of the hop (160 samples): the frames of
    the measurement start at the new first sample, so the end of the sound is found on a
    shifted grid and the trailing silence can move by less than one hop (keep 0.0123:
    0.2923125 -> 0.294625 s). The number of samples and the duration go down by exactly the
    removed samples; the loudness after is the loudness of the kept samples."""
    samples, row = trim(tmp_path, position, keep, noise_dbfs=noise_dbfs)
    cuts = find_trim_cuts(samples, SAMPLE_RATE, position, keep, **TRIM_DEFAULTS)

    assert row["status"] == "ok"
    for side, trimmed in [(LEADING, position != "end"), (TRAILING, position != "start")]:
        before = float(row[f"{side}_before"])
        after = float(row[f"{side}_after"])
        if trimmed:
            assert abs(after - min(before, keep)) <= HOP_S + 1e-12, side
        elif side == TRAILING and cuts["cut_start"] % 160 != 0:
            assert abs(after - before) < HOP_S, side
        else:
            assert row[f"{side}_after"] == row[f"{side}_before"], side

    kept = samples[cuts["cut_start"] : cuts["cut_end"]]
    removed = LENGTH - kept.size
    assert int(row["num_samples_before"]) - int(row["num_samples_after"]) == removed
    assert float(row["duration_s_after"]) == kept.size / SAMPLE_RATE
    loudness = measure_loudness(kept, -120.0)["average_loudness_dbfs"]
    assert float(row["average_loudness_dbfs_after"]) == loudness


@pytest.mark.parametrize("position", ["start", "end", "both"])
def test_keep_0(tmp_path, position):
    """--keep 0: the measured silence on each trimmed side is 0 (within one hop)."""
    _, row = trim(tmp_path, position, 0.0, noise_dbfs=-50.0)

    if position != "end":
        assert float(row[f"{LEADING}_after"]) <= HOP_S
    if position != "start":
        assert float(row[f"{TRAILING}_after"]) <= HOP_S


# Bandwidth before / after --trim both (Hz), measured with measure_bandwidth (stage 2).
# - zeros, smooth start/end: unchanged; all-zero Welch segments only change the divisor of the
#   average.
# - zeros, abrupt start/end: changes; the abrupt start/end is a broadband step, and the Welch
#   segments around it change with the cut (the segment grid starts at the new first sample,
#   and the last full segment changes).
# - noise in the silence at -45 dBFS: drops from 7960 to 3080 Hz; the flat spectrum of the
#   noise reached high frequencies, and trimming removes it (even 70 ms of kept noise is not
#   enough to keep it above -50 dB). At -50 dBFS and below the noise is too weak to matter.
BANDWIDTH_TABLE = [
    # smooth, noise_dbfs, before, {keep: after}
    (True, None, 3080.0, {0.0: 3080.0, 0.07: 3080.0, 0.0123: 3080.0}),
    (False, None, 4440.0, {0.0: 4320.0, 0.07: 4440.0, 0.0123: 4560.0}),
    (True, -45.0, 7960.0, {0.0: 3080.0, 0.07: 3080.0, 0.0123: 3080.0}),
    (True, -50.0, 3080.0, {0.0: 3080.0, 0.07: 3080.0, 0.0123: 3080.0}),
    (True, -60.0, 3080.0, {0.0: 3080.0, 0.07: 3080.0, 0.0123: 3080.0}),
    (True, -80.0, 3080.0, {0.0: 3080.0, 0.07: 3080.0, 0.0123: 3080.0}),
]


@pytest.mark.parametrize("keep", [0.0, 0.07, 0.0123])
@pytest.mark.parametrize(("smooth", "noise_dbfs", "before", "after"), BANDWIDTH_TABLE)
def test_bandwidth_table(tmp_path, keep, smooth, noise_dbfs, before, after):
    """Every number of the bandwidth table in the CHANGELOG (0.4.0)."""
    _, row = trim(tmp_path, "both", keep, smooth=smooth, noise_dbfs=noise_dbfs)

    assert row["status"] == "ok"
    assert float(row["bandwidth_hz_before"]) == before
    assert float(row["bandwidth_hz_after"]) == after[keep]


def test_no_op_start(tmp_path):
    """keep larger than the leading silence: output = input samples, status ok, warning."""
    samples, row = trim(tmp_path, "start", 0.5)

    assert row["status"] == "ok"
    assert row["warnings"] == "no-op: leading silence 0.4 s <= keep 0.5 s"
    assert np.array_equal(sf.read(tmp_path / "out.flac", dtype="float32")[0], samples)


def test_no_op_both_sides(tmp_path):
    samples, row = trim(tmp_path, "both", 0.5)

    assert row["status"] == "ok"
    assert row["warnings"] == (
        "no-op: leading silence 0.4 s <= keep 0.5 s; "
        "no-op: trailing silence 0.2923125 s <= keep 0.5 s"
    )
    assert np.array_equal(sf.read(tmp_path / "out.flac", dtype="float32")[0], samples)


def test_trailing_silence_on_shifted_grid(tmp_path):
    """The example of the docstring above, as a fixed value."""
    _, row = trim(tmp_path, "start", 0.0123)

    assert row[f"{TRAILING}_before"] == "0.2923125"
    assert row[f"{TRAILING}_after"] == "0.294625"


def test_no_op_one_side_of_both(tmp_path):
    """both, keep 0.35: the start is trimmed (0.4 s > 0.35 s), the end not (0.29 s): one
    warning."""
    _, row = trim(tmp_path, "both", 0.35)

    assert row["warnings"] == "no-op: trailing silence 0.2923125 s <= keep 0.35 s"
    assert int(row["num_samples_after"]) == LENGTH - (LEAD - round(0.35 * SAMPLE_RATE))


def test_all_silent(tmp_path):
    """No sound above the threshold: error, no file."""
    sf.write(tmp_path / "in.flac", np.zeros(16000, dtype=np.int16), SAMPLE_RATE)

    row = modify_file_with_report(
        tmp_path / "in.flac",
        tmp_path / "out.flac",
        "trim",
        tmp_path / "r.csv",
        {"trim_position": "both"},
    )

    assert row["status"] == "error"
    assert "all silence" in row["error"]
    assert row["num_samples_before"] == "16000"
    assert row["num_samples_after"] == NOT_MEASURED
    assert not (tmp_path / "out.flac").exists()


def test_report_trim_columns(tmp_path):
    """--trim both --keep 0.07: all five trim columns with the values used (also the
    defaults), everything else NO_CHANGE."""
    _, row = trim(tmp_path, "both", 0.07)

    assert (row["trim_position"], row["trim_keep_s"]) == ("both", "0.07")
    assert (row["trim_threshold_db"], row["trim_frame_ms"], row["trim_hop_ms"]) == (
        "-30.0",
        "25.0",
        "10.0",
    )
    assert all(
        row[column] == NO_CHANGE for column in PARAMETER_COLUMNS if not column.startswith("trim_")
    )


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"trim_position": "both", "trim_keep_s": -0.1}, "must be >= 0"),
        ({"trim_position": "middle"}, "trim_position must be one of"),
        ({"trim_position": "both", "trim_threshold_db": 0.0}, "must be < 0"),
        ({"trim_position": "both", "trim_frame_ms": 25.1}, "whole number of samples"),
        ({"trim_position": "both", "trim_hop_ms": 62.5625}, "whole number of samples"),
        ({"trim_position": "both", "trim_hop_ms": 0.03}, "whole number of samples"),
    ],
)
def test_bad_trim_params(tmp_path, params, message):
    """Python callers: a bad value gives an error row (the input passed its checks, so the
    features before are measured), no file."""
    write_trim_signal(tmp_path / "in.flac")

    row = modify_file_with_report(
        tmp_path / "in.flac", tmp_path / "out.flac", "trim", tmp_path / "r.csv", params
    )

    assert row["status"] == "error"
    assert message in row["error"]
    assert row["num_samples_before"] != NOT_MEASURED
    assert not (tmp_path / "out.flac").exists()


def test_normalize_params_trim():
    """Defaults filled in, numbers as float, order of MODIFICATION_PARAMETERS."""
    params = normalize_params("trim", {"trim_keep_s": 0, "trim_position": "end"})

    assert params == {
        "trim_position": "end",
        "trim_keep_s": 0.0,
        "trim_threshold_db": -30.0,
        "trim_frame_ms": 25.0,
        "trim_hop_ms": 10.0,
    }
    assert list(params) == [
        "trim_position",
        "trim_keep_s",
        "trim_threshold_db",
        "trim_frame_ms",
        "trim_hop_ms",
    ]


@pytest.mark.parametrize(
    ("modification", "params", "message"),
    [
        ("identity", {"gain_db": 1.0}, "do not belong"),
        ("gain", {"trim_keep_s": 0.0, "gain_db": 1.0}, "do not belong"),
        ("gain", {}, "needs the parameters"),
        ("trim", {"trim_keep_s": 0.0}, "needs the parameters"),
    ],
)
def test_normalize_params_refuses(modification, params, message):
    """A parameter of another modification or a missing required one: ValueError (before
    0.4.0 a wrong parameter crashed with a TypeError)."""
    with pytest.raises(ValueError, match=message):
        normalize_params(modification, params)


def test_modify_file_wrong_parameter(tmp_path):
    write_trim_signal(tmp_path / "in.flac")

    with pytest.raises(ValueError, match="do not belong"):
        modify_file(tmp_path / "in.flac", tmp_path / "out.flac", "identity", {"gain_db": 1.0})
    assert not (tmp_path / "out.flac").exists()
