import pytest

from audio_modifier.audio_io.resolve_output_format import resolve_output_format


def make_header(file_format, subtype):
    return {
        "format": file_format,
        "subtype": subtype,
        "sample_rate_hz": 16000,
        "channels": 1,
        "frames": 16000,
    }


@pytest.mark.parametrize(
    ("file_format", "subtype", "output_name", "expected"),
    [
        ("FLAC", "PCM_16", "out.flac", "flac16"),
        ("FLAC", "PCM_24", "out.flac", "flac24"),
        ("WAV", "PCM_16", "out.wav", "wav16"),
        ("WAV", "FLOAT", "out.wav", "wav-float"),
        ("WAVEX", "FLOAT", "out.wav", "wav-float"),
    ],
)
def test_resolve_output_format_original(file_format, subtype, output_name, expected):
    """original keeps the container and the sample format of a lossless input."""
    header = make_header(file_format, subtype)

    assert resolve_output_format(header, "original", output_name) == expected


@pytest.mark.parametrize(
    ("output_format", "output_name"),
    [("flac16", "out.flac"), ("flac24", "OUT.FLAC"), ("wav-float", "out.wav")],
)
def test_resolve_output_format_explicit(output_format, output_name):
    """An explicit format is used for any input, including a lossy one."""
    for header in [make_header("FLAC", "PCM_16"), make_header("MP3", "MPEG_LAYER_III")]:
        assert resolve_output_format(header, output_format, output_name) == output_format


@pytest.mark.parametrize(("file_format", "subtype"), [("OGG", "VORBIS"), ("OGG", "OPUS")])
def test_resolve_output_format_original_lossy(file_format, subtype):
    """A lossy input other than MP3 with original: refused (since 0.8.0 MP3 is written as MP3)."""
    with pytest.raises(ValueError, match="only for MP3.*flac16, flac24 or wav-float"):
        resolve_output_format(make_header(file_format, subtype), "original", "out.flac")


def test_resolve_output_format_original_mp3():
    """An MP3 input with original is written as MP3 (since 0.8.0); the name must end in .mp3."""
    header = make_header("MP3", "MPEG_LAYER_III")
    assert resolve_output_format(header, "original", "out.mp3") == "mp3"
    with pytest.raises(ValueError, match=r"must end with \.mp3"):
        resolve_output_format(header, "original", "out.flac")


@pytest.mark.parametrize(("file_format", "subtype"), [("WAV", "PCM_24"), ("AIFF", "PCM_16")])
def test_resolve_output_format_original_unsupported(file_format, subtype):
    with pytest.raises(ValueError, match="not supported"):
        resolve_output_format(make_header(file_format, subtype), "original", "out.wav")


@pytest.mark.parametrize(
    ("output_format", "output_name"),
    [
        ("flac16", "out.wav"),
        ("flac24", "out.flac.tmp"),
        ("wav-float", "out.flac"),
        ("original", "out.wav"),
    ],
)
def test_resolve_output_format_wrong_extension(output_format, output_name):
    with pytest.raises(ValueError, match="must end with"):
        resolve_output_format(make_header("FLAC", "PCM_16"), output_format, output_name)


def test_resolve_output_format_unknown():
    with pytest.raises(ValueError, match="unknown output format"):
        resolve_output_format(make_header("FLAC", "PCM_16"), "mp3", "out.mp3")
