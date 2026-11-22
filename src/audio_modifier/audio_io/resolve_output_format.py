from pathlib import Path

from audio_modifier.config import (
    LOSSY_FORMATS,
    ORIGINAL_FORMATS,
    OUTPUT_FORMAT_CHOICES,
    OUTPUT_FORMATS,
)


def resolve_output_format(
    header: dict[str, str | int], output_format: str, output_path: str | Path
) -> str:
    """Choose the output format: the requested one, or for "original" the format of the input,
    and check the extension of the output file.

    :param header: Header of the input file from read_header.
    :param output_format: Value of --output-format: original, flac16, flac24 or wav-float.
    :param output_path: Path of the output file.
    :returns: A key of OUTPUT_FORMATS in config.py.
    :raises ValueError: If the format is unknown, "original" is used with a lossy or an
        unsupported input, or the extension of the output file does not match the format.
    """
    if output_format not in OUTPUT_FORMAT_CHOICES:
        raise ValueError(
            f"unknown output format {output_format!r}, choose from {OUTPUT_FORMAT_CHOICES}"
        )

    resolved = output_format
    if output_format == "original":
        input_format = (header["format"], header["subtype"])
        if header["format"] in LOSSY_FORMATS:
            raise ValueError(
                f"--output-format original is not supported for lossy input "
                f"({header['format']} {header['subtype']}); it will be added with --codec, "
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
