# Changelog of audio-modifier

All notable changes to `audio-modifier` (the package `src/audio_modifier/`) are documented in
this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this program follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change an output file (a modification, a filter, a default value, a codec
setting or an output format) needs a new version in `src/audio_modifier/__init__.py` and an
entry in this file, so every output can be traced back to the version that wrote it.

## [0.3.0] - 2026-11-22

### Added

- `--gain DB` (e.g. `--gain -6`, `--gain=-6`, `--gain 2.5`): change the loudness by DB
  decibels. Every sample is multiplied by `10 ** (DB / 20)`, computed in float64 and returned
  as float32 (`change_gain`); nothing else changes (no normalisation, no limiter, no dither).
  `--gain 0` gives exactly the samples of `--identity`.
- The value must be a finite number: `nan`, `inf`, `-inf` and text that is not a number are
  refused by argparse (exit code 2). Python callers get a `ValueError` before anything is
  processed (no file, no row).
- The gain never clips: before it is applied, `check_gain_clipping` checks that the result
  fits the output format, i.e. the range of `flac16`/`flac24`/WAV 16-bit and, for `--gain`
  also with `wav-float`, full scale [-1, 1] (`GAIN_FLOAT_RANGE`), so FLAC 16-bit and WAV
  float inputs are treated the same way. Otherwise the run fails with a message naming the
  input peak, the peak after the gain and the largest gain without clipping, rounded down to
  0.01 dB so that this gain works, e.g. `gain +12.0 dB would clip (wav-float): input peak 0.5,
  after gain 1.991; largest gain without clipping: +6.02 dB`. No file is written; with
  `--report` the row has status `error` and the `_before` features measured.
- `MODIFICATION_CHECKS` in `modify_file.py`: checks of a modification that run before it is
  applied (now only for `gain`); `check_waveform` stays as the final, generic check.
- `FLOAT_PARAMETERS` in `config.py` and `normalize_params`: parameters converted to float
  before a run, in `modify_file` and `modify_file_with_report`, so the report always writes
  e.g. `-6.0` for `gain_db`, also when a Python caller passes the int `-6`.
- Report: `gain_db` holds the gain; all other parameter columns stay `NO_CHANGE`.

### Notes

- With 16-bit output the loudness changes by the gain within `20 * log10(1 + (1/65536) /
  rms_after)` dB (16-bit rounding). The rounding can also move the bandwidth by one frequency
  step (40 Hz) when the spectrum is within a few hundredths of a dB of the -50 dB threshold
  at the cut-off; with `wav-float` output the bandwidth does not change.

## [0.2.0] - 2026-11-22

### Added

- `--report PATH.csv` (optional): every run appends one row to one CSV report, so many runs
  (e.g. of a runner script) give a single table. Without `--report` the program behaves as in
  0.1.0, and the stage 2 feature functions are not even imported.
- Python function `modify_file_with_report(input_path, output_path, modification,
  report_path, params, output_format, overwrite)`: `modify_file` + features + report row, used
  by the CLI and meant for a runner script or notebook; returns the row. `modify_file` is
  unchanged.
- A missing or empty report is created with the header; missing parent folders are created.
  A report that does not end with `.csv` or has a different header stops the run before any
  audio is processed (no audio file, no row, exit code 1).
- A row is written for successful runs (`status` = `ok`) and for expected errors after argument
  parsing (`status` = `error`, `error` = the one-line message), e.g. input not mono or not
  16 kHz, existing output, wrong extension, clipping, ffmpeg error. On an error no audio file is
  written. No audio file is left without an `ok` row: after the output file was written, any
  failure removes it (an expected error during the measurement, which then gives an error row;
  an unexpected exception or an interruption such as `KeyboardInterrupt`, which is re-raised
  without a row; a failed write of the row, after which the error is printed and the exit code
  is 1).
- Columns (36, `REPORT_COLUMNS` in `config.py`, always in this order):
  - run: `timestamp_utc` (ISO 8601, UTC, milliseconds), `program_version`, `ffmpeg_version`
    (from `ffmpeg -version`), `status`, `error`, `warnings`
  - files: `input_path`, `output_path` (as given), `modification`, `output_format_requested`,
    `output_format`, `input_format`, `input_subtype`, `sample_rate_hz`
  - parameters of all planned modifications (the keyword arguments of a modification are named
    after them): `trim_position`, `trim_keep_s`, `trim_threshold_db`, `trim_frame_ms`,
    `trim_hop_ms`, `gain_db`, `lowpass_hz`, `codec`, `bitrate_kbps`, `resample_via_hz`
  - features, each as `_before` and `_after`: `num_samples`, `duration_s`,
    `leading_silence_s_-30dB`, `trailing_silence_s_-30dB`, `average_loudness_dbfs`,
    `bandwidth_hz` (names, units and the silence threshold suffix as in the stage 2 feature
    table)
- Features are measured only with `--report`, with the stage 2 functions and settings
  (`xai_audio_deepfake_shortcuts_audit.features`: `read_duration`, `measure_silence`,
  `measure_loudness`, `measure_bandwidth` and `features/config.py`), on waveforms decoded by
  audio_modifier: `_before` on the decoded input, whenever the input passed its checks and
  could be decoded (also when the run fails later, e.g. on clipping); `_after` on the output
  file decoded again (so the effect of writing is included). Only values are recorded, no
  tolerances.
- No empty cells; placeholders (constants in `config.py`): `NO_CHANGE` (a parameter not used
  in this run; for `--identity` all of them), `NONE` (no error, no warning) and `NOT_MEASURED`
  (a value that could not be measured or determined because of an error, e.g. all `_after`
  features of an error row). Read the report with
  `pd.read_csv(path, na_values=["NO_CHANGE", "NONE", "NOT_MEASURED"])`
  (`REPORT_NA_VALUES` in `config.py`). A bandwidth of digital silence is written as `nan`.
- Parallel runs may append to the same report: the file is locked with `fcntl.flock`
  (exclusive) while the header is checked and the row is appended; the row is written with one
  write call, flushed and synced. POSIX only (Linux, macOS); Windows is not supported.

## [0.1.0] - 2026-11-22

### Added

- Command `audio-modifier INPUT OUTPUT <modification> [--output-format F] [--overwrite]`, also
  runnable as `python -m audio_modifier`; `--version` prints `audio-modifier 0.1.0`.
- Exactly one modification per run (a required, mutually exclusive group of flags). The first
  modification is `--identity`: read and write the audio without any change.
- Python function `modify_file(input_path, output_path, modification, params, output_format,
  overwrite)` that does the whole job and returns a dictionary describing what was done.
- Input checks before any audio is written: the header is read with `soundfile.info` (header
  only; any soundfile error, a `RuntimeError`, becomes a clear error, also with older soundfile
  versions); the input must be mono and 16,000 Hz. The program never resamples or mixes
  channels.
- Decoding and encoding with ffmpeg only (the imageio-ffmpeg executable, as in `load_audio`):
  decoding to float32 at the file's own rate and channels (no `-ar`, no `-ac`), encoding from
  raw float32 (`f32le`, explicitly little-endian) through stdin. Samples stay float32 inside
  the program.
- Any text ffmpeg prints on stderr (it runs with `-v error`) is an error, also when ffmpeg exits
  with 0: ffmpeg can skip a damaged part of a file, print an error and still exit with 0.
- For lossless input (every format that is not lossy, i.e. not MP3 or OGG), the number of
  decoded samples must equal the number of frames in the header.
- The modified waveform is checked before encoding, for every modification: a non-empty 1-D
  float32 array with all values finite; for integer output (`flac16`, `flac24`, WAV 16-bit) all
  values inside the range the format stores without clipping (16-bit: [-1, 32767/32768];
  24-bit: [-1, (2**23 - 1)/2**23]), otherwise an error naming the largest absolute value, so
  ffmpeg never clips silently. WAV float output has no range limit.
- `--output-format`:
  - `original` (default): the same container and sample format as the input; supported for
    FLAC 16-bit, FLAC 24-bit, WAV 16-bit PCM and WAV 32-bit float. Lossy input (MP3, AAC/M4A,
    OGG/Opus) with `original` gives an error (to be added with `--codec`); any other input
    format gives an error.
  - `flac16`, `flac24`, `wav-float`: FLAC 16-bit, FLAC 24-bit, WAV 32-bit float.
  - The extension of OUTPUT must match the format (`.flac` / `.wav`).
- Output files are written with ffmpeg's bitexact flags and without metadata. They are first
  written to a temporary file in the output folder and then renamed, so no output file is left
  after an error.
- OUTPUT must not exist (unless `--overwrite`) and must not be INPUT; missing parent folders of
  OUTPUT are created.
- Expected errors print one line on stderr (`audio-modifier: error: ...`) and exit with code 1;
  wrong arguments exit with code 2 (argparse).
