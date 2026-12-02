import numpy as np
import pytest
import soundfile as sf
from codec_helpers import SAMPLE_RATE, burst_in_silence, mp3_length
from report_helpers import read_report

from audio_modifier.audio_io.average_bitrate_kbps import average_bitrate_kbps
from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.audio_io.encode_audio import encode_audio
from audio_modifier.audio_io.mp3_bitrate_not_below import mp3_bitrate_not_below
from audio_modifier.cli import main


@pytest.fixture
def mp3_file(tmp_path):
    """A 3 s MP3 input (libmp3lame at 32 kbps, 16 kHz mono)."""
    path = tmp_path / "in.mp3"
    encode_audio(burst_in_silence(48000), SAMPLE_RATE, path, "mp3", 32)
    return path


@pytest.mark.parametrize(
    ("kbps", "expected"), [(7.0, 8), (8.0, 8), (35.2, 40), (40.0, 40), (40.1, 48), (200.0, 160)]
)
def test_mp3_bitrate_not_below(kbps, expected):
    assert mp3_bitrate_not_below(kbps) == expected


def test_average_bitrate(mp3_file):
    """A 32 kbps constant-bitrate MP3: average about 32 kbps (plus the header frame)."""
    average = average_bitrate_kbps(mp3_file, sf.info(mp3_file).frames, SAMPLE_RATE)
    assert 32 <= average < 36


@pytest.mark.parametrize("args", [["--identity"], ["--gain=-6"]])
def test_mp3_input_original_writes_mp3(tmp_path, mp3_file, capsys, args):
    """MP3 input with original: an .mp3 output (16 kHz mono) and a warning on stderr and in the
    report naming the chosen bitrate. No length check: the output has what the codec gives
    (the same number of samples here, 48000 = 83 * 576 + 192)."""
    output = tmp_path / "out.mp3"
    report = tmp_path / "r.csv"
    assert main([str(mp3_file), str(output), *args, "--report", str(report)]) == 0

    stderr = capsys.readouterr().err
    _, rows = read_report(report)
    row = rows[0]
    average = average_bitrate_kbps(mp3_file, sf.info(mp3_file).frames, SAMPLE_RATE)
    chosen = mp3_bitrate_not_below(average)
    assert (row["status"], row["output_format"]) == ("ok", "mp3")
    for text in [stderr, row["warnings"]]:
        assert "encoded as MP3 again" in text
        assert (
            f"{chosen} kbps constant, not below the input's average of about {average:.1f} kbps"
            in text
        )
    info = sf.info(output)
    assert (info.format, info.samplerate, info.channels) == ("MP3", SAMPLE_RATE, 1)
    assert decode_audio(output).size == mp3_length(decode_audio(mp3_file).size)
    assert int(row["num_samples_after"]) == decode_audio(output).size


def test_mp3_input_above_one_written_again(tmp_path, capsys):
    """An MP3 input whose decoded peak is above 1 (from a sine with peak 1.2) is written as MP3
    again with original: no range error since 0.10.0 (notebook 11g), the usual warning."""
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    sine = (1.2 * np.sin(2 * np.pi * 1000 * time)).astype(np.float32)
    input_path = encode_audio(sine, SAMPLE_RATE, tmp_path / "in.mp3", "mp3", 80)
    assert np.abs(decode_audio(input_path)).max() > 1

    output = tmp_path / "out.mp3"
    assert main([str(input_path), str(output), "--identity"]) == 0

    assert "encoded as MP3 again" in capsys.readouterr().err
    assert np.abs(decode_audio(output)).max() > 1


def test_mp3_input_original_end_padding_recorded(tmp_path, capsys):
    """No length check (the same rule as --codec): an MP3 input with 12 samples in its last
    frame is written again with 35 extra samples at the end; the run is ok and the report
    records the new length and duration."""
    length = 122 * 576 + 12
    mp3_input = tmp_path / "in.mp3"
    sf.write(tmp_path / "source.wav", np.resize(burst_in_silence(), length), SAMPLE_RATE)
    args = [str(tmp_path / "source.wav"), str(mp3_input), "--codec", "mp3", "--bitrate", "32"]
    assert main(args) == 0
    decoded_input = decode_audio(mp3_input).size
    assert decoded_input == mp3_length(length) == length + 35

    report = tmp_path / "r.csv"
    assert (
        main([str(mp3_input), str(tmp_path / "out.mp3"), "--identity", "--report", str(report)])
        == 0
    )
    _, rows = read_report(report)
    row = rows[0]
    assert row["status"] == "ok"
    assert int(row["num_samples_before"]) == decoded_input
    assert int(row["num_samples_after"]) == mp3_length(decoded_input)


def test_mp3_input_lossless_output_has_no_warning(tmp_path, mp3_file, capsys):
    """MP3 input with flac24: no new compression, no warning."""
    report = tmp_path / "r.csv"
    args = [str(mp3_file), str(tmp_path / "out.flac"), "--identity", "--output-format", "flac24"]
    assert main([*args, "--report", str(report)]) == 0

    _, rows = read_report(report)
    assert rows[0]["warnings"] == "NONE"
    assert "MP3 again" not in capsys.readouterr().err


def test_encode_audio_bitrate_rules(tmp_path):
    """A lossy format needs a bitrate, a lossless one must not get one."""
    waveform = np.zeros(1600, dtype=np.float32)
    with pytest.raises(ValueError, match="needs a bitrate"):
        encode_audio(waveform, SAMPLE_RATE, tmp_path / "a.mp3", "mp3")
    with pytest.raises(ValueError, match="needs a bitrate"):
        encode_audio(waveform, SAMPLE_RATE, tmp_path / "a.flac", "flac16", 32)


def test_warning_is_one_line(tmp_path, mp3_file, capsys):
    """The warning has no "; " inside (the report joins warnings with "; " and the CLI splits
    them again), so it is printed as one line."""
    assert main([str(mp3_file), str(tmp_path / "out.mp3"), "--identity"]) == 0
    lines = [line for line in capsys.readouterr().err.splitlines() if "warning" in line]
    assert len(lines) == 1
    assert lines[0].endswith("(use --output-format flac16, flac24 or wav-float to avoid it)")
