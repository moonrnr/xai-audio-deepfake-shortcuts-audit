from pathlib import Path

from audio_modifier import __version__
from audio_modifier.audio_io.average_bitrate_kbps import average_bitrate_kbps
from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.audio_io.encode_audio import encode_audio
from audio_modifier.audio_io.mp3_bitrate_not_below import mp3_bitrate_not_below
from audio_modifier.audio_io.read_header import read_header
from audio_modifier.audio_io.resolve_output_format import resolve_output_format
from audio_modifier.checks.check_input import check_input
from audio_modifier.checks.check_waveform import check_waveform
from audio_modifier.checks.normalize_params import normalize_params
from audio_modifier.config import (
    CHANNELS,
    FULL_SCALE_RANGE,
    LOSSY_FORMATS,
    OUTPUT_FORMATS,
    SAMPLE_RATE_HZ,
    VALUE_CHANGING_MODIFICATIONS,
)
from audio_modifier.modifications.codec.apply_codec import apply_codec
from audio_modifier.modifications.gain.change_gain import change_gain
from audio_modifier.modifications.gain.check_gain_clipping import check_gain_clipping
from audio_modifier.modifications.identity import identity
from audio_modifier.modifications.lowpass.limit_bandwidth_named import limit_bandwidth_named
from audio_modifier.modifications.resample.resample_via import resample_via
from audio_modifier.modifications.trim.check_trim import check_trim
from audio_modifier.modifications.trim.trim_silence import trim_silence

# modification name -> function f(waveform, sample_rate, **params) -> waveform
MODIFICATIONS = {
    "identity": identity,
    "gain": change_gain,
    "trim": trim_silence,
    "lowpass": limit_bandwidth_named,
    "resample": resample_via,
    "codec": apply_codec,
}

# checks of a modification before it is applied, with a message about that modification; they
# raise ValueError or return a list of warnings:
# modification name -> function f(waveform, sample_rate, value_range, output_format, **params)
MODIFICATION_CHECKS = {"gain": check_gain_clipping, "trim": check_trim}


def modify_file(
    input_path: str | Path,
    output_path: str | Path,
    modification: str,
    params: dict | None = None,
    output_format: str = "original",
    overwrite: bool = False,
) -> dict:
    """Apply one modification to one audio file and write the result.

    Every check runs before any audio is written: the input must be mono at SAMPLE_RATE_HZ,
    the output format and the extension must match, the output must not exist (unless
    overwrite) and must not be the input, the checks of the modification (MODIFICATION_CHECKS,
    e.g. that a gain does not clip) must pass, and the modified waveform must be finite and
    inside the range the output format stores without clipping; a modification that changes
    sample values (VALUE_CHANGING_MODIFICATIONS) must stay inside full scale [-1, 1] also for
    float output.

    :param input_path: Path of the input audio file.
    :param output_path: Path of the output file; missing parent folders are created.
    :param modification: A key of MODIFICATIONS: "identity", "gain", "trim", "lowpass",
        "resample" or "codec".
    :param params: Keyword arguments of the modification, e.g. {"gain_db": -6.0}; None for no
        arguments. They are checked and completed by normalize_params (defaults filled in,
        numbers converted to float).
    :param output_format: original, flac16, flac24 or wav-float; "original" writes an MP3
        input as MP3 again (the smallest MP3 bitrate not below the input's average bitrate),
        with a warning. With "codec" it must be "original": the output is the MP3 (.mp3) or AAC
        (.m4a) file written by the encoder.
    :param overwrite: Replace output_path if it already exists.
    :returns: Dictionary describing what was done, with "params" (the values used) and
        "warnings" (list of texts, e.g. for a --trim side that did not change, or for an MP3
        written again).
    :raises FileNotFoundError: If the input file or ffmpeg cannot be found.
    :raises FileExistsError: If output_path exists and overwrite is False.
    :raises ValueError: If an argument, the input file or the modified waveform is not
        accepted.
    :raises RuntimeError: If ffmpeg fails or prints an error, or the number of decoded samples
        does not match the header of a lossless input.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    params = normalize_params(modification, params)

    if modification not in MODIFICATIONS:
        raise ValueError(
            f"unknown modification {modification!r}, choose from {sorted(MODIFICATIONS)}"
        )
    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")
    if output_path.resolve() == input_path.resolve():
        raise ValueError(f"output file must not be the input file: {output_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output file already exists (use --overwrite): {output_path}")

    header = read_header(input_path)
    check_input(header, SAMPLE_RATE_HZ, CHANNELS)
    resolved_format = resolve_output_format(
        header, output_format, output_path, params.get("codec") if modification == "codec" else None
    )

    waveform = decode_audio(input_path)
    is_lossless = header["format"] not in LOSSY_FORMATS
    if is_lossless and waveform.size != header["frames"]:
        raise RuntimeError(
            f"decoded {waveform.size} samples but the header of {input_path} says "
            f"{header['frames']}"
        )

    # range of the output format; full scale also for float output when the modification
    # changes sample values
    value_range = OUTPUT_FORMATS[resolved_format]["range"]
    if value_range is None and modification in VALUE_CHANGING_MODIFICATIONS:
        value_range = FULL_SCALE_RANGE
    warnings = []
    if modification in MODIFICATION_CHECKS:
        warnings = MODIFICATION_CHECKS[modification](
            waveform, header["sample_rate_hz"], value_range, resolved_format, **params
        )
    modified = MODIFICATIONS[modification](waveform, header["sample_rate_hz"], **params)
    check_waveform(modified, value_range, resolved_format)

    # a lossy output is the encoded file itself (no decoding back, no length check: the end
    # padding of MP3 is a property of the codec and shows in the report): --codec with its
    # bitrate, or an MP3 input with "original" written as MP3 again, never at a lower bitrate
    # than the input's average and with a warning
    bitrate_kbps = None
    if modification == "codec":
        bitrate_kbps = params["bitrate_kbps"]
    elif OUTPUT_FORMATS[resolved_format]["lossy"]:
        average = average_bitrate_kbps(input_path, header["frames"], header["sample_rate_hz"])
        bitrate_kbps = mp3_bitrate_not_below(average)
        chosen = "not below" if bitrate_kbps >= average else "the highest MP3 bitrate, below"
        warnings.append(
            f"MP3 input with --output-format original: the output is encoded as MP3 again "
            f"({bitrate_kbps} kbps constant, {chosen} the input's average of about "
            f"{average:.1f} kbps), which adds a new lossy compression (use --output-format "
            "flac16, flac24 or wav-float to avoid it)"
        )
    encode_audio(modified, header["sample_rate_hz"], output_path, resolved_format, bitrate_kbps)
    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "modification": modification,
        "params": params,
        "output_format": resolved_format,
        "input_format": header["format"],
        "input_subtype": header["subtype"],
        "sample_rate_hz": header["sample_rate_hz"],
        "num_samples": int(modified.size),
        "warnings": list(warnings),
        "version": __version__,
    }
