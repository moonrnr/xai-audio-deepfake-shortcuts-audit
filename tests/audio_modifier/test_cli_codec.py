import hashlib

import numpy as np
import pytest
import soundfile as sf
from codec_helpers import SAMPLE_RATE, mp3_length
from lowpass_helpers import white_noise
from report_helpers import read_report

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.cli import main
from audio_modifier.config import NO_CHANGE, NOT_MEASURED, PARAMETER_COLUMNS
from audio_modifier.modify_file_with_report import modify_file_with_report


def write_input(path, waveform, subtype="PCM_16"):
    sf.write(path, waveform, SAMPLE_RATE, subtype=subtype)
    return path


@pytest.fixture
def noise_file(tmp_path):
    return write_input(tmp_path / "in.flac", white_noise(1.0))


@pytest.mark.parametrize(
    ("codec", "bitrate", "name", "value"),
    [("mp3", "32", "out.mp3", "32.0"), ("aac", "48", "out.m4a", "48.0")],
)
def test_cli_codec_report(tmp_path, noise_file, capsys, codec, bitrate, name, value):
    """--codec ... --bitrate ... --report writes the codec file itself; codec and bitrate_kbps
    filled, other parameters NO_CHANGE, output_format = the codec."""
    output = tmp_path / name
    report = tmp_path / "r.csv"
    args = [str(noise_file), str(output), "--codec", codec, "--bitrate", bitrate]
    assert main([*args, "--report", str(report)]) == 0

    _, rows = read_report(report)
    row = rows[0]
    assert (row["status"], row["modification"], row["output_format"]) == ("ok", "codec", codec)
    assert (row["codec"], row["bitrate_kbps"]) == (codec, value)
    columns = ("codec", "bitrate_kbps")
    assert all(row[c] == NO_CHANGE for c in PARAMETER_COLUMNS if c not in columns)
    assert int(row["num_samples_after"]) == decode_audio(output).size


def test_mp3_file_is_written(tmp_path, noise_file, capsys):
    """--codec mp3 writes an MP3 file (16 kHz mono) as the encoder wrote it."""
    output = tmp_path / "out.mp3"
    assert main([str(noise_file), str(output), "--codec", "mp3", "--bitrate", "32"]) == 0
    info = sf.info(output)
    assert (info.format, info.samplerate, info.channels) == ("MP3", SAMPLE_RATE, 1)


def test_mp3_end_padding_in_the_report(tmp_path, capsys):
    """No length check: an input with 12 samples in its last MP3 frame gives 35 extra samples,
    and the report shows them (num_samples and duration after)."""
    length = 122 * 576 + 12
    input_path = write_input(tmp_path / "in.flac", np.resize(white_noise(1.0), length))
    report = tmp_path / "r.csv"
    args = [str(input_path), str(tmp_path / "out.mp3"), "--codec", "mp3", "--bitrate", "32"]
    assert main([*args, "--report", str(report)]) == 0

    _, rows = read_report(report)
    row = rows[0]
    assert (int(row["num_samples_before"]), int(row["num_samples_after"])) == (
        length,
        mp3_length(length),
    )
    assert float(row["duration_s_after"]) > float(row["duration_s_before"])


def test_m4a_duration_from_samples(tmp_path, noise_file, capsys):
    """soundfile cannot read an .m4a header: duration after = decoded samples / sample rate."""
    report = tmp_path / "r.csv"
    args = [str(noise_file), str(tmp_path / "out.m4a"), "--codec", "aac", "--bitrate", "24"]
    assert main([*args, "--report", str(report)]) == 0

    _, rows = read_report(report)
    row = rows[0]
    assert float(row["duration_s_after"]) == int(row["num_samples_after"]) / SAMPLE_RATE


@pytest.mark.parametrize(
    ("args", "name"),
    [
        (["--bitrate", "32"], "out.flac"),
        (["--codec", "mp3"], "out.mp3"),
        (["--codec", "mp3", "--bitrate", "50"], "out.mp3"),
        (["--codec", "mp3", "--bitrate", "32.5"], "out.mp3"),
        (["--codec", "aac", "--bitrate", "4"], "out.m4a"),
        (["--codec", "aac", "--bitrate", "128"], "out.m4a"),
        (["--codec", "aac", "--bitrate", "nan"], "out.m4a"),
        (["--codec", "opus", "--bitrate", "32"], "out.mp3"),
        (["--identity", "--bitrate", "32"], "out.flac"),
        (["--codec", "mp3", "--bitrate", "32", "--gain", "-6"], "out.mp3"),
        (["--codec", "mp3", "--bitrate", "32", "--output-format", "flac16"], "out.mp3"),
        (["--codec", "mp3", "--bitrate", "32", "--output-format", "original"], "out.mp3"),
    ],
)
def test_cli_codec_argument_errors(tmp_path, noise_file, capsys, args, name):
    with pytest.raises(SystemExit) as exit_info:
        main([str(noise_file), str(tmp_path / name), *args])

    assert exit_info.value.code == 2
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize(("codec", "name"), [("mp3", "out.flac"), ("aac", "out.mp3")])
def test_wrong_extension(tmp_path, noise_file, capsys, codec, name):
    """The output must end in .mp3 / .m4a: error (exit 1), no file."""
    args = [str(noise_file), str(tmp_path / name), "--codec", codec, "--bitrate", "48"]
    assert main(args) == 1
    assert "must end with" in capsys.readouterr().err
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize(
    ("params", "output_format", "message"),
    [
        ({"codec": "mp3", "bitrate_kbps": 50}, "original", "only the bitrates"),
        ({"codec": "mp3", "bitrate_kbps": 32}, "flac16", "cannot be used with --codec"),
    ],
)
def test_errors_from_python_are_error_rows(tmp_path, noise_file, params, output_format, message):
    row = modify_file_with_report(
        noise_file, tmp_path / "out.mp3", "codec", tmp_path / "r.csv", params, output_format
    )

    assert row["status"] == "error"
    assert message in row["error"]
    assert row["codec"] == "mp3"
    assert not (tmp_path / "out.mp3").exists()


def test_missing_bitrate_from_python_is_refused(tmp_path, noise_file):
    """A required parameter is missing: ValueError before anything is processed, no row."""
    with pytest.raises(ValueError, match="needs the parameters"):
        modify_file_with_report(
            noise_file, tmp_path / "out.mp3", "codec", tmp_path / "r.csv", {"codec": "mp3"}
        )
    assert not (tmp_path / "r.csv").exists()


def test_codec_overshoot_is_not_an_error(tmp_path):
    """The codec's own overshoot is not a clipping error: the file is what the encoder wrote
    (a square wave at 0.95 decodes with a peak above 1)."""
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    square = 0.95 * np.sign(np.sin(2 * np.pi * 200 * time + 0.1))
    input_path = write_input(tmp_path / "in.wav", square.astype(np.float32), "FLOAT")
    row = modify_file_with_report(
        input_path,
        tmp_path / "out.mp3",
        "codec",
        tmp_path / "r.csv",
        {"codec": "mp3", "bitrate_kbps": 32},
    )

    assert row["status"] == "ok"
    assert np.abs(decode_audio(tmp_path / "out.mp3")).max() > 1


@pytest.mark.parametrize(("codec", "name"), [("mp3", "out.mp3"), ("aac", "out.m4a")])
def test_input_above_one_is_written(tmp_path, codec, name):
    """A WAV float input with a sample of 1.5 is written as MP3 or AAC (no range since 0.10.0,
    notebook 11g): status ok, a file, the features after measured."""
    samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    samples[4000:8000] = 0.5
    samples[5000] = 1.5
    input_path = write_input(tmp_path / "in.wav", samples, "FLOAT")
    row = modify_file_with_report(
        input_path,
        tmp_path / name,
        "codec",
        tmp_path / "r.csv",
        {"codec": codec, "bitrate_kbps": 32},
    )

    assert (row["status"], row["error"]) == ("ok", "NONE")
    assert row["bandwidth_hz_after"] != NOT_MEASURED
    assert (tmp_path / name).exists()


def test_codec_keeps_values_above_one(tmp_path):
    """MP3 keeps values above 1.0 (notebook 11g): a 1 kHz sine with peak 1.2 decodes with a peak
    above 1 (about 0.96 times the input level) in many samples."""
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    sine = (1.2 * np.sin(2 * np.pi * 1000 * time)).astype(np.float32)
    input_path = write_input(tmp_path / "in.wav", sine, "FLOAT")
    args = [str(input_path), str(tmp_path / "out.mp3"), "--codec", "mp3", "--bitrate", "80"]
    assert main(args) == 0

    decoded = decode_audio(tmp_path / "out.mp3")
    assert 1.1 < np.abs(decoded).max() < 1.2
    assert np.sum(np.abs(decoded) > 1) > 1000


def test_same_input_twice_byte_identical(tmp_path, noise_file, capsys):
    """Two runs on the same input write byte-identical .m4a files."""
    digests = []
    for name in ["a.m4a", "b.m4a"]:
        args = [str(noise_file), str(tmp_path / name), "--codec", "aac", "--bitrate", "24"]
        assert main(args) == 0
        digests.append(hashlib.md5((tmp_path / name).read_bytes()).hexdigest())
    assert digests[0] == digests[1]
