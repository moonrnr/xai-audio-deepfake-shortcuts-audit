import argparse
import sys

from audio_modifier import __version__
from audio_modifier.config import OUTPUT_FORMAT_CHOICES, REPORT_NA_VALUES
from audio_modifier.modify_file import modify_file
from audio_modifier.parse_finite_float import parse_finite_float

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
    parser.add_argument("output", metavar="OUTPUT", help="output file (.flac or .wav)")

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
        "the result must fit the output format (also [-1, 1] for wav-float), otherwise an error "
        "names the largest gain without clipping",
    )

    parser.add_argument(
        "--output-format",
        choices=OUTPUT_FORMAT_CHOICES,
        default="original",
        help="format of OUTPUT: original (same as INPUT; lossless input only), flac16, "
        "flac24 or wav-float (default: original)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing OUTPUT")
    parser.add_argument(
        "--report",
        metavar="PATH.csv",
        help="append one row (run, files, parameters, features before and after) to this CSV "
        "file; created with a header if missing",
    )
    args = parser.parse_args(argv)
    if args.gain_db is not None:
        modification, params = "gain", {"gain_db": args.gain_db}
    else:
        modification, params = args.modification, {}

    if args.report is None:
        try:
            result = modify_file(
                args.input,
                args.output,
                modification,
                params=params,
                output_format=args.output_format,
                overwrite=args.overwrite,
            )
        except (OSError, ValueError, RuntimeError) as error:
            print(f"{PROGRAM}: error: {error}", file=sys.stderr)
            return 1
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
            output_format=args.output_format,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"{PROGRAM}: error: report: {error}", file=sys.stderr)
        return 1
    if row["status"] != "ok":
        print(f"{PROGRAM}: error: {row['error']} (row written to {args.report})", file=sys.stderr)
        return 1
    print(
        f"wrote {row['output_path']} ({row['modification']}, {row['output_format']}), "
        f"row written to {args.report}"
    )
    return 0
