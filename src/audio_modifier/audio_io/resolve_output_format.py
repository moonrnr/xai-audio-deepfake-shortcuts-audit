from pathlib import Path

from audio_modifier.config import (
    LOSSY_FORMATS,
    ORIGINAL_FORMATS,
    OUTPUT_FORMAT_CHOICES,
    OUTPUT_FORMATS,
)


def resolve_output_format(
    header: dict[str, str | int],
    output_format: str,
    output_path: str | Path,
    codec: str | None = None,
) -> str:
    """Choose the output format: the requested one, or for "original" the format of the input
    (an MP3 input is written as MP3 again; modify_file warns about it), or with --codec the
    codec itself, and check the extension of the output file.

    :param header: Header of the input file from read_header.
    :param output_format: Value of --output-format: original, flac16, flac24 or wav-float.
    :param output_path: Path of the output file.
    :param codec: The codec of --codec ("mp3" or "aac"), or None; with a codec the output is
        the encoded file and output_format must be "original" (no format given).
    :returns: A key of OUTPUT_FORMATS in config.py.
    :raises ValueError: If the format is unknown, "original" is used with a lossy input other
        than MP3 or an unsupported input, a format is given together with a codec, or the
        extension of the output file does not match the format.
    """
    if output_format not in OUTPUT_FORMAT_CHOICES:
        raise ValueError(
            f"unknown output format {output_format!r}, choose from {OUTPUT_FORMAT_CHOICES}"
        )

    resolved = output_format
    if codec is not None:
        if output_format != "original":
            raise ValueError(
                f"--output-format {output_format} cannot be used with --codec: the output is the "
                f"{codec} file itself"
            )
        resolved = codec
    elif output_format == "original":
        input_format = (header["format"], header["subtype"])
        if header["format"] in LOSSY_FORMATS and input_format not in ORIGINAL_FORMATS:
            raise ValueError(
                f"--output-format original is not supported for lossy input "
                f"({header['format']} {header['subtype']}), only for MP3; "
                "use --output-format flac16, flac24 or wav-float"
            )
        if input_format not in ORIGINAL_FORMATS:
            raise ValueError(
                f"--output-format original is not supported for {header['format']} "
                f"{header['subtype']} input, use --output-format flac16, flac24 or wav-float"
            )
        resolved = ORIGINAL_FORMATS[input_format]

    extension = OUTPUT_FORMATS[resolved]["extension"]
    if Path(output_path).suffix.lower() != extension:
        raise ValueError(
            f"output file must end with {extension} for output format {resolved}: {output_path}"
        )
    return resolved
