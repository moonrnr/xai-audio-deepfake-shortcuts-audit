import argparse
import sys

from audio_modifier import __version__
from audio_modifier.checks.normalize_params import normalize_params
from audio_modifier.checks.parse_finite_float import parse_finite_float
from audio_modifier.config import (
    AAC_BITRATE_RANGE_KBPS,
    CODECS,
    DEFAULT_LOWPASS_DESIGN,
    LOWPASS_DESIGNS,
    MP3_BITRATES_KBPS,
    NONE,
    OUTPUT_FORMAT_CHOICES,
    PARAMETER_DEFAULTS,
    REPORT_NA_VALUES,
    SAMPLE_RATE_HZ,
    TRIM_POSITIONS,
)
from audio_modifier.modifications.codec.validate_codec_params import validate_codec_params
from audio_modifier.modifications.lowpass.validate_lowpass_hz import validate_lowpass_hz
from audio_modifier.modifications.resample.validate_resample_via_hz import (
    validate_resample_via_hz,
)
from audio_modifier.modifications.trim.validate_trim_params import validate_trim_params
from audio_modifier.modify_file import modify_file

PROGRAM = "audio-modifier"


def main(argv: list[str] | None = None) -> int:
    """Command line of audio-modifier: parse the arguments and call modify_file.

    :param argv: Arguments without the program name; None for sys.argv[1:].
    :returns: Exit code: 0 on success, 1 on an expected error (argparse exits with 2 on wrong
        arguments).
    """
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description="Apply exactly one modification to one mono 16 kHz audio file.",
        epilog="--report appends one row per run (also for an error) to one CSV file, which "
        "several runs may write at the same time (Linux, macOS). Empty values are written as "
        f"placeholders; read the report with pd.read_csv(path, na_values={REPORT_NA_VALUES}).",
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    parser.add_argument("input", metavar="INPUT", help="input audio file (mono, 16 kHz)")
    parser.add_argument(
        "output", metavar="OUTPUT", help="output file (.flac or .wav; .mp3 or .m4a with --codec)"
    )

    modifications = parser.add_argument_group("modification (choose exactly one)")
    choice = modifications.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--identity",
        dest="modification",
        action="store_const",
        const="identity",
        help="read and write the audio without any change",
    )
    choice.add_argument(
        "--gain",
        dest="gain_db",
        metavar="DB",
        type=parse_finite_float,
        help="change the loudness by DB decibels, e.g. --gain -6 or --gain=-6; never clips: "
        "the result must fit the range of the output format (no limit for wav-float and mp3), "
        "otherwise an error names the largest gain without clipping",
    )
    choice.add_argument(
        "--trim",
        dest="trim_position",
        choices=TRIM_POSITIONS,
        help="remove the silence at the start, the end or both, found as in stage 2 "
        "(measure_silence); samples are only removed, never changed",
    )
    choice.add_argument(
        "--lowpass",
        dest="lowpass_hz",
        metavar="HZ",
        type=parse_finite_float,
        help="low-pass filter without delay: from HZ up to half the sample rate the complete "
        "filter attenuates by at least the stopband attenuation of the design (see "
        "--lowpass-design); 0 < HZ < 8000; never clips (no limit for wav-float and mp3)",
    )
    choice.add_argument(
        "--resample-via",
        dest="resample_via_hz",
        metavar="HZ",
        type=parse_finite_float,
        help="resample 16 kHz -> HZ -> 16 kHz (librosa.resample, soxr_hq), which removes the "
        "frequencies above HZ / 2; no delay, same length; HZ a whole number, 0 < HZ < 16000; "
        "never clips (no limit for wav-float and mp3)",
    )
    choice.add_argument(
        "--codec",
        dest="codec",
        choices=CODECS,
        help="write OUTPUT as an MP3 (.mp3, libmp3lame) or AAC (.m4a, ffmpeg's native "
        "encoder) file, 16 kHz mono with the constant bitrate of --bitrate; the file is "
        "exactly what the encoder writes (MP3 may add a few samples at the end); "
        "--output-format is not allowed",
    )

    # option of --codec; default None, so it is known whether it was given
    codec_options = parser.add_argument_group("options of --codec (required with --codec)")
    codec_options.add_argument(
        "--bitrate",
        dest="bitrate_kbps",
        metavar="KBPS",
        type=parse_finite_float,
        help=f"constant bitrate in kbps: mp3 one of {', '.join(map(str, MP3_BITRATES_KBPS))}; "
        f"aac a whole number from {AAC_BITRATE_RANGE_KBPS[0]} to {AAC_BITRATE_RANGE_KBPS[1]}",
    )

    # option of --lowpass; default None, so it is known whether it was given
    lowpass_options = parser.add_argument_group(
        "options of --lowpass (only allowed with --lowpass)"
    )
    lowpass_options.add_argument(
        "--lowpass-design",
        dest="lowpass_design",
        metavar="NAME",
        choices=list(LOWPASS_DESIGNS),
        help=f"filter design, one of {', '.join(LOWPASS_DESIGNS)} (all 80 dB; default: "
        f"{DEFAULT_LOWPASS_DESIGN}, a linear-phase FIR with a 200 Hz transition band)",
    )

    # options of --trim; default None, so it is known whether they were given
    trim_options = parser.add_argument_group("options of --trim (only allowed with --trim)")
    trim_options.add_argument(
        "--keep",
        dest="trim_keep_s",
        metavar="S",
        type=parse_finite_float,
        help="seconds of silence to keep on each trimmed side, >= 0 "
        f"(default: {PARAMETER_DEFAULTS['trim_keep_s']})",
    )
    trim_options.add_argument(
        "--trim-threshold-db",
        dest="trim_threshold_db",
        metavar="DB",
        type=parse_finite_float,
        help="silence threshold in dB relative to the loudest frame, < 0 "
        f"(default: {PARAMETER_DEFAULTS['trim_threshold_db']}, as in stage 2)",
    )
    trim_options.add_argument(
        "--trim-frame-ms",
        dest="trim_frame_ms",
        metavar="MS",
        type=parse_finite_float,
        help="frame length in ms, a whole number of samples at 16 kHz "
        f"(default: {PARAMETER_DEFAULTS['trim_frame_ms']}, as in stage 2)",
    )
    trim_options.add_argument(
        "--trim-hop-ms",
        dest="trim_hop_ms",
        metavar="MS",
        type=parse_finite_float,
        help="step between two frames in ms, a whole number of samples at 16 kHz "
        f"(default: {PARAMETER_DEFAULTS['trim_hop_ms']}, as in stage 2)",
    )

    parser.add_argument(
        "--output-format",
        choices=OUTPUT_FORMAT_CHOICES,
        default=None,
        help="format of OUTPUT: original (same as INPUT; an MP3 INPUT is written as MP3 again, "
        "with a warning), flac16, flac24 or wav-float (default: original; not allowed with "
        "--codec)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing OUTPUT")
    parser.add_argument(
        "--report",
        metavar="PATH.csv",
        help="append one row (run, files, parameters, features before and after) to this CSV "
        "file; created with a header if missing",
    )
    args = parser.parse_args(argv)
    trim_names = ["trim_keep_s", "trim_threshold_db", "trim_frame_ms", "trim_hop_ms"]
    trim_given = {name: getattr(args, name) for name in trim_names}
    trim_given = {name: value for name, value in trim_given.items() if value is not None}
    if trim_given and args.trim_position is None:
        parser.error(
            "--keep, --trim-threshold-db, --trim-frame-ms and --trim-hop-ms are only allowed "
            "with --trim"
        )
    if args.lowpass_design is not None and args.lowpass_hz is None:
        parser.error("--lowpass-design is only allowed with --lowpass")
    if args.bitrate_kbps is not None and args.codec is None:
        parser.error("--bitrate is only allowed with --codec")
    if args.codec is not None and args.bitrate_kbps is None:
        parser.error("--codec needs --bitrate")
    if args.codec is not None and args.output_format is not None:
        parser.error("--output-format is not allowed with --codec (the output is the codec file)")
    output_format = "original" if args.output_format is None else args.output_format

    if args.gain_db is not None:
        modification, params = "gain", {"gain_db": args.gain_db}
    elif args.lowpass_hz is not None:
        modification, params = "lowpass", {"lowpass_hz": args.lowpass_hz}
        if args.lowpass_design is not None:
            params["lowpass_design"] = args.lowpass_design
        try:
            validate_lowpass_hz(args.lowpass_hz, SAMPLE_RATE_HZ)
        except ValueError as error:
            parser.error(str(error))
    elif args.resample_via_hz is not None:
        modification, params = "resample", {"resample_via_hz": args.resample_via_hz}
        try:
            validate_resample_via_hz(args.resample_via_hz, SAMPLE_RATE_HZ)
        except ValueError as error:
            parser.error(str(error))
    elif args.codec is not None:
        modification = "codec"
        params = {"codec": args.codec, "bitrate_kbps": args.bitrate_kbps}
        try:
            validate_codec_params(args.codec, args.bitrate_kbps)
        except ValueError as error:
            parser.error(str(error))
    elif args.trim_position is not None:
        modification = "trim"
        params = normalize_params("trim", {"trim_position": args.trim_position, **trim_given})
        try:
            validate_trim_params(**params, sample_rate=SAMPLE_RATE_HZ)
        except ValueError as error:
            parser.error(str(error))
    else:
        modification, params = args.modification, {}

    if args.report is None:
        try:
            result = modify_file(
                args.input,
                args.output,
                modification,
                params=params,
                output_format=output_format,
                overwrite=args.overwrite,
            )
        except (OSError, ValueError, RuntimeError) as error:
            print(f"{PROGRAM}: error: {error}", file=sys.stderr)
            return 1
        for warning in result["warnings"]:
            print(f"{PROGRAM}: warning: {warning}", file=sys.stderr)
        print(
            f"wrote {result['output_path']} ({result['modification']}, {result['output_format']})"
        )
        return 0

    # imported only here: measuring the features loads librosa, which takes time
    from audio_modifier.modify_file_with_report import modify_file_with_report

    try:
        row = modify_file_with_report(
            args.input,
            args.output,
            modification,
            args.report,
            params=params,
            output_format=output_format,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"{PROGRAM}: error: report: {error}", file=sys.stderr)
        return 1
    if row["status"] != "ok":
        print(f"{PROGRAM}: error: {row['error']} (row written to {args.report})", file=sys.stderr)
        return 1
    if row["warnings"] != NONE:
        for warning in row["warnings"].split("; "):
            print(f"{PROGRAM}: warning: {warning}", file=sys.stderr)
    print(
        f"wrote {row['output_path']} ({row['modification']}, {row['output_format']}), "
        f"row written to {args.report}"
    )
    return 0
