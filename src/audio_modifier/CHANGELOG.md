# Changelog of audio-modifier

All notable changes to `audio-modifier` (the package `src/audio_modifier/`) are documented in
this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this program follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change an output file (a modification, a filter, a default value, a codec
setting or an output format) needs a new version in `src/audio_modifier/__init__.py` and an
entry in this file, so every output can be traced back to the version that wrote it.

## [1.0.0] - 2026-12-09

### Changed

- **First stable version**, used in the main study (`docs/experiment_plan.md`). No change of
  the program since 0.10.0 besides the version number: the same modifications, defaults, codec
  settings, output formats, messages and report columns.
- Only the `program_version` column of the report (and the output of `--version`) changes:
  `0.10.0` -> `1.0.0`.

## [0.10.0] - 2026-12-02

### Changed

- **No range limit for MP3 and AAC.** `mp3` and `aac` outputs (`--codec`, and MP3 written again
  with `--output-format original`) now follow the same rule as `wav-float`: only the finite
  check of `check_waveform` remains. Evidence: notebook 11g
  (`results/audio_modifier/11g_output_format_above_full_scale_check_output/clipping_check.csv`),
  which writes signals above 1.0 with the program's own `encode_audio` and `decode_audio`,
  without the range check. For a 1 kHz sine with peak 1.2:
  - `flac16`, `flac24`, `wav16`: every value above 1.0 is cut to exactly 1.0, silently (no
    error, no ffmpeg message), so these formats keep their range check (error, no file);
  - `wav-float`: all values kept exactly;
  - MP3 32/80/160: values above 1.0 kept (peak 1.149–1.164, about 0.96 times the input
    level);
  - AAC 24/48/96: the tops are not cut (peak 1.21–1.24 near the start).
  In notebook 11g, AAC also lowered the loud parts of signals with a peak at or above about
  0.95 (sine 1.2: peak 0.959 after 0.5 s at 48 and 96 kbps, 0.997 at 24 kbps); this is accepted
  as a side effect of the codec.
- `--gain` with an `mp3` or `aac` output no longer has a clipping limit (`check_gain_clipping`
  gets no range, as for `wav-float`).
- Error messages of `flac16`, `flac24` and `wav16` give the same hint:
  - range error (`check_waveform`): `samples outside the range of flac16 [-1.0,
    0.999969482421875] (largest absolute value 1.0034...): flac16 would cut them; use
    --output-format wav-float` (was: `... would be clipped: largest absolute value ...; lower
    the level`);
  - gain clipping error (`check_gain_clipping`): `...; largest gain without clipping: +0.44 dB;
    or use --output-format wav-float`.
- Report: no column or placeholder changes. Runs that failed for MP3/AAC with values above 1.0
  now write a file (status ok, features after measured); the `error` column of range and gain
  clipping errors has the new text.
- Help texts of `--gain`, `--lowpass` and `--resample-via` ("no limit for wav-float and mp3")
  and the comments about the ranges ("do not cut values above 1.0") updated.

### Removed

- `FULL_SCALE_RANGE` from `config.py` (it was only the range of `mp3` and `aac`; nothing uses
  it any more, also not in `notebooks/` or `src/notebook_utils/`).

### Proof that nothing else changed

- `check_audio_modifier_outputs.py compare` against the 0.9.0 baseline (97 runs, unchanged
  runs and inputs): 14 runs differ, and only in stderr and the report `error` column (the new
  message texts); every output MD5, exit code, status and every other report column is the
  same. They are the 12 range errors of flac16 / flac24 / wav16
  (`real_lowpass3800`, `real_lowpass3800_report`, `real_lowpass3800_flac16_report`,
  `real_lowpass3800_flac24_report`, `real_resample8000`, `real_resample8000_report` and the six
  same `square_*` runs) and the 2 gain clipping errors (`error_gain_clipping_report`,
  `error_square_gain6_flac16_report`). No run of the old baseline failed for MP3/AAC above 1.0
  (all its inputs have a peak at or below 1.0), so no output changed.
- New inputs `loud.wav` (1 kHz sine, peak 1.2, WAV float, written by ffmpeg with bitexact: a
  WAV float file written by soundfile differs between runs) and `loud.mp3` (MP3 80 kbps of it)
  and 5 new runs: `loud_codec_mp3_32_report` and `loud_codec_aac_96_report` (ok; loudness
  -1.43 -> -1.88 dBFS after MP3 and -3.26 dBFS after AAC), `loud_identity_report` (wav-float,
  ok, unchanged), `error_loud_identity_flac16_report` (the new range message),
  `loud_song_identity_report` (MP3 input above 1.0 written as MP3 again, ok, with the usual
  warning). New baseline: 102 runs; `compare` against it: no differences.

### Tests

- Changed: `test_cli_codec.py::test_input_above_full_scale_is_an_error` ->
  `test_input_above_one_is_written` (mp3 and aac: a WAV float input with 1.5 is written, status
  ok); `test_cli_lowpass.py::test_lowpass_overshoot_clips` (new range message);
  `test_cli_gain.py::test_cli_gain_clipping_report` and
  `test_change_gain.py::test_positive_gain_that_clips` (the gain message ends with the
  wav-float hint).
- New: `test_check_waveform.py::test_range_error_message`,
  `test_check_waveform.py::test_formats_without_range` (wav-float, mp3, aac: range None, 1.5
  passes, NaN refused), `test_cli_codec.py::test_codec_keeps_values_above_one` (MP3 80 of a
  sine with peak 1.2 decodes with a peak between 1.1 and 1.2),
  `test_mp3_original.py::test_mp3_input_above_one_written_again` (MP3 input with decoded peak
  above 1 written as MP3 again with `original`).

## [0.9.0] - 2026-12-02

### Changed

- **The output format alone decides the range; wav-float has none.** Since 0.5.0 every
  modification that changes sample values (`gain`, `lowpass`, `resample`) had to stay inside
  full scale [-1, 1] even with `--output-format wav-float`, which stores any value without
  clipping. Real data does not fit this rule: SONICS songs decode with peaks up to 1.21 and
  In-the-Wild files have peaks up to 1.16 in the original files, and ASVspoof (peak 1.0) goes
  slightly above 1 after `--lowpass` / `--resample-via` (e.g. 1.0035 after `--lowpass 3800`).
  In the main study every output is written as wav-float (also ASVspoof), with `--identity` in
  wav-float as the reference, so these runs must not fail.
  - wav-float: no range check for any modification; only the checks of `check_waveform`
    remain (a non-empty 1-D float32 array, every value finite). `--gain` no longer raises a
    clipping error for wav-float (`check_gain_clipping` returns no error and no warning when
    `value_range` is None); a gain that overflows float32 (e.g. `--gain 1000`) is still refused
    as "not finite".
  - flac16, flac24, wav16: unchanged, the integer range of the format.
  - mp3 and aac (`--codec`, and MP3 written by `original`): unchanged, [-1, 1] before encoding
    (`FULL_SCALE_RANGE`). Whether the encoders keep values above 1 is not tested.
  - Notebook 11f (6 SONICS songs, 66 runs) re-run: errors 17 -> 13. Variant B (wav-float)
    `--lowpass 3000` and `--resample-via 8000` now succeed on the two songs with peak > 1.0 that
    failed before (`fake_30657_suno_1`, peak 1.072: after 1.067 / 1.064; `fake_51673_udio_1`,
    peak 1.146: after 1.112 / 1.055), so all 30 variant B runs are ok. Variant A (MP3 again) and
    AAC 48 are unchanged (10 and 3 errors, same rows).
- Removed `VALUE_CHANGING_MODIFICATIONS` from `config.py` (nothing uses it any more, also not in
  `notebooks/` or `src/notebook_utils/`). `FULL_SCALE_RANGE` stays: it is the range of mp3 and
  aac.

### Fixed

Stale texts (no behaviour change):

- Help of OUTPUT: "(.flac or .wav; .mp3 or .m4a with --codec)" instead of "(.flac or .wav)".
- Help of `--gain`, `--lowpass` and `--resample-via`: "no limit for wav-float" instead of
  "[-1, 1] / full scale also for wav-float".
- `read_header`: the error for an unreadable lossy header (e.g. `.m4a` input) says the input is
  not supported (soundfile cannot read its header), without promising lossy input "with
  --codec" (`--codec` is an output).
- Docstrings and comments that stated the old rule: `modify_file`, `check_gain_clipping`,
  `check_waveform`, `config.py` (also "parameters of the modifications not added yet": all
  exist now) and `modifications/codec/__init__.py` (since 0.8.0 nothing is decoded back).

### Proof that nothing else changed

- `check_audio_modifier_outputs.py compare` against the 0.8.0 baseline (92 runs, unchanged
  RUNS): exactly two runs differ, both former full-scale errors with wav-float, now ok:
  `real_lowpass3800_wav-float_report` (was 1.0035 > 1) and
  `square_lowpass3800_wav-float_report` (was 1.130 > 1): exit code 1 -> 0, stderr empty, an
  output file, status ok and the features after measured. Every other run gives the same MD5,
  exit code, stderr and report row (except `timestamp_utc` and `program_version`), including
  all flac16 / flac24 / wav16 range errors and the wav16 gain clipping error.
- New runs (since 0.9.0): `square_gain6_wav-float_report` (ok, peak about 1.9),
  `error_square_gain6_flac16_report` (clipping error), `square_resample8000_wav-float_report`
  and `real_resample8000_wav-float_report` (ok above 1), `error_gain_not_finite_wav-float_report`
  (`--gain 1000`: "not finite"). New baseline: 97 runs.

### Tests

- Changed: `test_positive_gain_that_clips` and `test_gain_limit` (flac16 and flac24 only),
  `test_cli_gain_clipping_report` (now `--output-format flac16`),
  `test_lowpass_overshoot_clips` and `test_resample_overshoot_clips` (wav-float case replaced by
  flac24), `test_full_scale_only_for_value_changing` -> `test_wav_float_no_range_check`
  (identity, trim, gain 0, lowpass and resample on an input with 1.5 are all written),
  `test_input_above_full_scale_is_an_error` (mp3 and aac), `test_read_header_m4a` (new message).
- New: `test_positive_gain_wav_float_no_limit` (+6 dB on peak 0.7 -> written, peak about 1.397),
  `test_gain_not_finite_wav_float` (+1000 dB -> "not finite", no file),
  `test_lowpass_above_one_by_format` and `test_resample_above_one_by_format` (input peak 1.2:
  wav-float written with a peak above 1; flac16 and flac24 give the range error and no file),
  `test_check_gain_clipping.py` (`value_range` None: no error, no warning; with a range still an
  error).

## [0.8.0] - 2026-11-22

Tested with **ffmpeg 9.0** (imageio-ffmpeg 0.8.1, macOS arm64): MP3 and AAC files can depend on
the ffmpeg build (libmp3lame, the native aac encoder), so a different ffmpeg can give different
output files.

### Added

- `--codec {mp3,aac}` with `--bitrate KBPS` (required with `--codec` and only allowed with it,
  otherwise exit 2): OUTPUT is the encoded file itself, exactly as the encoder writes it
  (16 kHz mono, constant bitrate `-b:a`); nothing is decoded back and written again.
  - `mp3`: `libmp3lame`, OUTPUT must end in `.mp3`; only the MPEG-2 bitrates allowed at 16 kHz:
    8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160 kbps (`MP3_BITRATES_KBPS`).
  - `aac`: ffmpeg's native `aac` encoder (not `aac_at`), OUTPUT must end in `.m4a`; whole kbps
    from 8 to 96 (`AAC_BITRATE_RANGE_KBPS`): 96 kbps is the most an AAC frame of 1024 samples
    carries at 16 kHz mono (6144 bits per channel: 6144 * 16000 / 1024); above it ffmpeg clamps
    with a warning. 8 is the lowest MP3 rate. All MP3 rates and the AAC values 8, 9, 50, 95, 96
    encode without any ffmpeg message (tests).
  - `--output-format` is not allowed with `--codec` (exit 2); from Python, `output_format` must
    stay `"original"` (otherwise a `ValueError`, i.e. an error row).
  - Report columns `codec` and `bitrate_kbps` (already in the header; the bitrate is written as
    a float, e.g. `32.0`); `output_format` is `mp3` or `aac`. A bad bitrate from Python is an
    error row; a missing `bitrate_kbps` is refused before anything is processed (no row), like
    every required parameter.
- `--output-format original` with an MP3 input (any modification, also `--identity`) writes MP3
  again (`.mp3`, 16 kHz mono, constant bitrate) with a warning in the `warnings` column and on
  stderr. The bitrate is the smallest MP3 bitrate not below the input's average bitrate (file
  size / duration; e.g. 35.2 -> 40 kbps; above 160 kbps: 160, and the warning says it is below),
  so the new compression never lowers the bitrate. OGG inputs with `original` are still refused.
- `encode_audio(..., bitrate_kbps=None)`: a bitrate for the lossy formats `mp3` and `aac`
  (entries of `OUTPUT_FORMATS` that `--output-format` does not offer).
- Features after an `.m4a` output: soundfile cannot read the header of an `.m4a` file, so its
  `duration_s` is the number of decoded samples / 16000; every other feature (and the duration
  of every other format) is measured as before. For MP3 the header duration equals the decoded
  samples / 16000 (e.g. 70319 -> 4.3949375 s).

### Changed

- Two tests changed: `original` with an MP3 input is no longer refused (it writes MP3; a `.flac`
  name is now refused because the output must end in `.mp3`), OGG is still refused.
- The help of `--output-format` no longer says "lossless input only".
- No existing output changes: the non-codec runs of `check_audio_modifier_outputs.py` give the
  same MD5s, exit codes and report rows as 0.7.0 (only the usage text of argument errors now
  lists `--codec` and `--bitrate`). The script got codec runs, an MP3 input and a new baseline.

### Notes (measured; documented, not compensated)

- **No length check for lossy outputs** (`--codec` and MP3 written by `original`): the end
  padding of MP3 is a property of the codec. When the input length leaves 1 to 46 samples in the
  last MP3 frame (n mod 576 in 1..46, about 7.5 % of lengths), the MP3 file decodes to
  47 - (n mod 576) extra samples at the end, at every bitrate (start aligned; the extra samples
  are not silence). The run is ok and the report records it (`num_samples_after`,
  `duration_s_after`), e.g. ASVspoof LA_E_5849185 with `--codec mp3`: 70284 -> 70319 samples.
  AAC keeps the number of samples (1203 consecutive lengths checked).
- **No time shift**: cross-correlation lag 0 for every codec and bitrate (tests, also with the
  MP3 end padding, and all 27 runs of notebook 11e).
- **MP3 level**: ffmpeg's `libmp3lame` encoding scales the signal by 0.95 (-0.445 dB) at every
  bitrate and frequency (pure tones 440 / 1000 / 3000 Hz, 32 and 160 kbps; the same from float
  or integer input, and when the MP3 is decoded by libsndfile instead of ffmpeg), so every MP3
  output is 0.445 dB quieter. AAC changes the level of a tone by less than 0.005 dB. Notebook 11e
  shows it in the column `loudness_change_db`.
- **The codec's overshoot is not a clipping error**: the file is what the encoder wrote; the
  waveform is checked against full scale before encoding (range of the `mp3` / `aac` format), so
  an input above 1 is still an error, but a square wave at 0.95 decodes with a peak of about
  1.31 after MP3 32. (`codec` is not one of `VALUE_CHANGING_MODIFICATIONS`: the samples are not
  changed before writing.)
- **Bandwidth**: white noise: MP3 7400 Hz at 32, 80 and 160 kbps (libmp3lame cuts at about
  7.3-7.4 kHz at every rate), AAC 8000 Hz at 24, 48 and 96 kbps. Speech (notebook 11e): MP3
  7240-7280 Hz; AAC 7520-8000 Hz (lower only at 24 kbps). The codec can also ADD measured
  bandwidth: In-the-Wild 10197 (3200 Hz) gives 6200 Hz with MP3 32.
- **Average bitrate of a short MP3**: the size includes the header frame and tags, so a short
  file reads high (a 2 s file written at 40 kbps reads 42.6 kbps and is written again at 48).

## [0.7.0] - 2026-11-22

### Added

- `--resample-via HZ` (in the group of modifications; HZ a whole number, 0 < HZ < 16000,
  otherwise exit 2; from Python a `ValueError`, so `modify_file_with_report` writes an error
  row): resample 16 kHz -> HZ -> 16 kHz (`resample_via`), which removes the frequencies above
  HZ / 2. Report column `resample_via_hz` (already in the header; written as a float, e.g.
  `8000.0`, like `lowpass_hz`); the other parameters stay `NO_CHANGE`.
- Both directions use `librosa.resample` with `res_type="soxr_hq"` (`RESAMPLE_RES_TYPE` in
  `config.py`), given explicitly although it is librosa's default, so a change of that default
  cannot change an output silently. Measured with **librosa 0.11.0 and soxr 1.1.0** (soxr is a
  dependency of librosa, not declared separately). `scipy.signal.resample_poly` was measured
  too and not used: with its default filter the round trip is only 9 dB down at HZ / 2 and the
  measured bandwidth of white noise is 600-900 Hz above HZ / 2.
- Measured round trip with soxr_hq (white noise, Welch with the stage 2 frames):

  | HZ | at HZ/2 - 400 | at HZ/2 | at HZ/2 + 200 | at HZ/2 + 400 | bandwidth of white noise |
  |---|---|---|---|---|---|
  | 8000 | 0.0 dB | -57.1 dB | -72.4 dB | -81.1 dB | 3920 Hz (-2 steps) |
  | 11025 | -0.2 dB | -64.7 dB | -76.6 dB | -83.9 dB | 5400 Hz (-2.8 steps) |
  | 12000 | -0.5 dB | -66.0 dB | -77.3 dB | -84.4 dB | 5880 Hz (-3 steps) |

  The measured bandwidth is 2 to 3 steps (80-120 Hz) BELOW HZ / 2 (soxr cuts just below the new
  Nyquist frequency); the tests pin the values of their noise.
- No delay: an impulse stays exactly in place and symmetric (to 1e-6) when it is more than about
  12.5 ms (200 samples) from each end; closer to an end, soxr's own edge handling makes the
  result slightly asymmetric at 11025 and 12000 Hz, but the peak does not move. Outside the
  recording counts as digital silence: all zeros stay zeros, the silence around a sound is
  unchanged in the tests.
- Length: librosa keeps sample 0 at time 0 and rounds each length up, so the round trip is
  never shorter than the input and has 0 to ceil(16000 / HZ) extra samples, all at the end
  (8000: 0-1, 11025: 0-2, 12000: 0-1; measured for input lengths 1-3000 and a few long ones);
  they are cut, so the length stays the same. A shorter result (it never happens) would be a
  `RuntimeError`, not padding.
- Time: one round trip takes about 0.3-0.6 ms for 3 s and 12-27 ms for 200 s of audio.

### Changed

- `resample` is a value-changing modification (`VALUE_CHANGING_MODIFICATIONS`): the result must
  stay inside full scale [-1, 1] also for `wav-float`, like `gain` and `lowpass`. Resampling
  overshoots: a square wave at 0.95 reaches 1.11 (8000), 1.16 (11025) and 1.23 (12000), which is
  a clipping error.
- No existing output changes: the 60 runs of
  `draft_notes_files/dev/scripts/check_audio_modifier_outputs.py` give the same MD5s, exit codes
  and report rows as 0.6.0 (only the usage text of argument errors now lists
  `--resample-via`). The script got `--resample-via 8000` runs and a new baseline.

## [0.6.0] - 2026-11-22

### Added

- `--lowpass-design NAME`, only allowed together with `--lowpass` (otherwise exit 2). The named
  designs are in `LOWPASS_DESIGNS` in `config.py`, all with 80 dB stopband attenuation (the
  same as in notebook 11a):

  | name | design |
  |---|---|
  | `fir_kaiser_200` | FIR, Kaiser window, transition band 200 Hz (**default**) |
  | `butterworth_8` | Butterworth, order 8 |
  | `butterworth_16` | Butterworth, order 16 |
  | `chebyshev2_8` | Chebyshev type II, order 8 |
  | `elliptic_6` | elliptic, order 6, pass ripple 0.1 dB |

  An unknown name exits with 2 in the CLI (argparse lists the names); from Python
  (`modify_file`, `modify_file_with_report`) it is a `ValueError` "unknown lowpass design ...,
  choose from [...]", so `modify_file_with_report` writes an error row and no audio file.
- Report column `lowpass_design` (a parameter column, right after `lowpass_hz`): the name of
  the design actually used, also when the default was not named; `NO_CHANGE` for the other
  modifications. `normalize_params` fills in the default (`PARAMETER_DEFAULTS`), as for the
  settings of `--trim`.
- `resolve_lowpass_design(name)` (name -> design dictionary) and
  `limit_bandwidth_named(waveform, sample_rate, lowpass_hz, lowpass_design)`, the function
  `modify_file` now runs for `"lowpass"`. `limit_bandwidth(..., design=None)` is unchanged and
  still takes any design dictionary (notebook 11a; `None` = the default design).

### Changed

- **The default design is final:** `fir_kaiser_200` (`DEFAULT_LOWPASS_DESIGN`). It is a
  standard linear-phase FIR low-pass (no shift or distortion in time), and in the visual check
  of notebook 11a it cut closest to the cut-off: bandwidth after `--lowpass 3800` 3720–3760 Hz,
  against 3400–3520 Hz for the elliptic design, 3360–3480 Hz for Chebyshev II and down to
  2520 Hz for Butterworth 8 (`results/audio_modifier/11a_lowpass_filter_choice_output/features.csv`).
  The "PROVISIONAL" note of 0.5.0 no longer applies.
- `--lowpass` without `--lowpass-design` writes byte-identical files to 0.5.1 (the default
  design dictionary did not change; `LOWPASS_DESIGN` is now `LOWPASS_DESIGNS["fir_kaiser_200"]`).
  Checked with `draft_notes_files/dev/scripts/check_audio_modifier_outputs.py`: all 48 output
  files of its 60 runs have the same MD5 as with 0.5.1, exit codes are the same, and the
  report rows differ only by the new column (and the usage text of argument errors, which now
  lists `--lowpass-design`). The script's baseline was written again with 0.6.0.
- **The report header changes** (37 instead of 36 columns): a report written by an older version
  is refused, as before, so start a new report file.

## [0.5.1] - 2026-11-22

### Changed

- The modules of `src/audio_modifier/` are sorted into subpackages by topic (moved with
  `git mv`, so their history is kept); only import lines changed, no function, signature,
  default, message or output:
  ```
  src/audio_modifier/
    __init__.py  __main__.py  CHANGELOG.md  config.py
    cli.py  modify_file.py  modify_file_with_report.py
    audio_io/        find_ffmpeg, get_ffmpeg_version, read_header, decode_audio,
                     encode_audio, resolve_output_format
    checks/          check_input, check_waveform, normalize_params, parse_finite_float
    modifications/   identity
      gain/          change_gain, check_gain_clipping
      trim/          trim_silence, find_trim_cuts, check_trim, validate_trim_params
      lowpass/       limit_bandwidth, design_lowpass, design_butterworth, design_chebyshev2,
                     design_elliptic, design_fir_kaiser, check_lowpass_design,
                     lowpass_response_db, apply_zero_phase, validate_lowpass_hz
    report/          measure_features, check_report_header, append_report_row,
                     build_report_row, format_report_value
  ```
  Every subfolder has an `__init__.py` with a one-line docstring and no re-exports. The I/O
  folder is `audio_io`, not `io`, so it is never confused with the standard library.
- No output file, CLI option, default, message or report column changed: 60 runs
  (`--identity`, `--gain`, `--trim`, `--lowpass`, all output formats, with and without
  `--report`, errors included) on synthetic signals and on LA_E_5849185 give byte-identical
  output files (MD5), the same exit codes and stderr, and report rows that differ only in
  `timestamp_utc` and `program_version`
  (`draft_notes_files/dev/scripts/check_audio_modifier_outputs.py`, not part of the package).
- Unchanged paths: the console script `audio-modifier = "audio_modifier.cli:main"`,
  `python -m audio_modifier`, `audio_modifier.config`,
  `audio_modifier.modify_file.modify_file` and
  `audio_modifier.modify_file_with_report.modify_file_with_report`.
- New import paths of the functions a notebook may call directly (the old paths
  `audio_modifier.<module>.<function>` no longer exist):

  | function | new import |
  |---|---|
  | `limit_bandwidth` | `from audio_modifier.modifications.lowpass.limit_bandwidth import limit_bandwidth` |
  | `design_lowpass` | `from audio_modifier.modifications.lowpass.design_lowpass import design_lowpass` |
  | `lowpass_response_db` | `from audio_modifier.modifications.lowpass.lowpass_response_db import lowpass_response_db` |
  | `apply_zero_phase` | `from audio_modifier.modifications.lowpass.apply_zero_phase import apply_zero_phase` |
  | `change_gain` | `from audio_modifier.modifications.gain.change_gain import change_gain` |
  | `trim_silence` | `from audio_modifier.modifications.trim.trim_silence import trim_silence` |
  | `find_trim_cuts` | `from audio_modifier.modifications.trim.find_trim_cuts import find_trim_cuts` |
  | `identity` | `from audio_modifier.modifications.identity import identity` |
  | `measure_features` | `from audio_modifier.report.measure_features import measure_features` |
  | `decode_audio` | `from audio_modifier.audio_io.decode_audio import decode_audio` |
  | `encode_audio` | `from audio_modifier.audio_io.encode_audio import encode_audio` |
  | `read_header` | `from audio_modifier.audio_io.read_header import read_header` |
  | `check_waveform` | `from audio_modifier.checks.check_waveform import check_waveform` |

  Every other module follows the same rule: `audio_modifier.<folder>.<module>.<function>`
  with the folder from the tree above.

## [0.5.0] - 2026-11-22

### Added

- `--lowpass HZ` (finite, 0 < HZ < 8000): low-pass filter without delay (`limit_bandwidth`).
  One meaning for every design: from HZ up to the Nyquist frequency the COMPLETE zero-phase
  filter attenuates by at least the `stop_atten_db` of the design. The length does not change.
  Report column `lowpass_hz` (float, e.g. `3800.0`); the other parameters stay `NO_CHANGE`.
- **The default design is PROVISIONAL**: `LOWPASS_DESIGN = {"type": "fir_kaiser",
  "stop_atten_db": 80.0, "transition_hz": 200.0}` in `config.py`, until the design is chosen
  in notebook `11a_lowpass_filter_choice` (step 5b); changing it is a new version. The CLI and
  `modify_file` always use `LOWPASS_DESIGN`; the design is not a CLI option and not a report
  column, so the version of a report row tells which design was used.
- `limit_bandwidth(waveform, sample_rate, lowpass_hz, design=None)` for the notebook, with four
  zero-phase designs (`design_lowpass`; scipy, IIR filters as second-order sections):
  - `{"type": "butterworth", "order": N, "stop_atten_db": A}`: forwards and backwards; the
    -3 dB point of one pass is placed so that the complete filter is A dB down at HZ
    (`t_c = t_HZ * (10 ** (A / 20) - 1) ** (-1 / (2N))`, `t = tan(pi f / fs)`);
  - `{"type": "chebyshev2", "order": N, "stop_atten_db": A}`: forwards and backwards, stopband
    edge HZ, A / 2 per pass;
  - `{"type": "elliptic", "order": N, "pass_ripple_db": rp, "stop_atten_db": A}`: forwards and
    backwards, rp / 2 and A / 2 per pass; the passband edge is computed so that the stopband
    starts at HZ (stopband edge of the analog prototype found with `brentq`, then the
    bilinear transform);
  - `{"type": "fir_kaiser", "transition_hz": W, "stop_atten_db": A}`: symmetric FIR of odd
    length applied once, centred; passband edge HZ - W, `firwin` cut-off HZ - W / 2; the
    length from `kaiserord` grows until A is reached.
  Every design is checked on 20 001 frequencies from HZ to Nyquist (`check_lowpass_design`); a
  design that cannot meet the definition (e.g. a FIR passband edge HZ - W <= 0 Hz) is an
  error, never a silent change. Passband with the test cut-offs (attenuation of the complete
  filter at HZ - 200, HZ - 80 and HZ - 40 Hz):

  | design (test values) | HZ | passband edge | HZ - 200 | HZ - 80 | HZ - 40 | size |
  |---|---|---|---|---|---|---|
  | Butterworth 8, 60 dB | 7760 / 3800 / 1000 | 7631 / 2754 / 654 Hz (6 dB) | 0.5 / 49.0 / 28.7 dB | 20.8 / 55.6 / 48.2 | 38.6 / 57.8 / 54.2 | 4 sections |
  | Chebyshev II 8, 60 dB | 7760 / 3800 / 1000 | monotonic, 0 dB at 0 Hz | 0.0 / 17.3 / 0.5 | 0.1 / 36.8 / 15.4 | 3.2 / 46.4 / 31.6 | 4 sections |
  | elliptic 6, 0.1 dB, 60 dB | 7760 / 3800 / 1000 | 7729 / 3494 / 888 Hz (ripple 0.1 dB) | 0.1 / 5.4 / 0.1 | 0.0 / 30.3 / 3.6 | 0.0 / 42.7 / 23.5 | 3 sections |
  | FIR Kaiser 80 dB, 200 Hz (default) | 7760 / 3800 / 1000 | HZ - 200 Hz (ripple < 0.01 dB) | 0.0 | 10.8 / 11.3 / 10.9 | 28.0 / 31.2 / 28.7 | 403 / 437 / 411 taps |

- Edges: outside the recording counts as digital silence, the same for every design (FIR:
  direct convolution with zeros outside, so samples the filter does not reach stay exactly 0;
  IIR: `LOWPASS_PAD_S` = 1 s of zeros on each side, forwards and backwards with zero initial
  state; the impulse response must die out within it). All zeros stay all zeros; an impulse
  stays in place.
- `scipy>=1.15` is now a declared dependency (it was only installed through librosa and
  scikit-learn).

### Changed

- Full scale [-1, 1] (`FULL_SCALE_RANGE`, formerly `GAIN_FLOAT_RANGE`) now applies to every
  modification that changes sample values (`VALUE_CHANGING_MODIFICATIONS`: `gain`, `lowpass`,
  later resample and codec), also with `wav-float` output; `identity` and `trim` only copy or
  cut samples, so for them only the range of the output format applies, as before. A filter
  can raise peaks (overshoot); `check_waveform` then gives the clipping error (no file). Its
  message now says "lower the level" instead of suggesting `--output-format wav-float`. The
  specific `--gain` message stays.

### Notes: what --lowpass changes besides the bandwidth

- The measured bandwidth can be up to 3 steps (120 Hz) ABOVE HZ although the filter
  attenuates by at least `stop_atten_db` there: `measure_bandwidth` uses Welch with a Hann
  window of 400 samples, which spreads the energy just below the cut-off into the next 40 Hz
  steps (noise cut off ideally at 4000 Hz measures -3.3, -14.2, -36.3, -45.5 and -51.9 dB 0 to
  4 steps above it: bandwidth 4120 Hz). White noise, measured bandwidth in Hz
  (`test_noise_bandwidth`):

  | design | HZ 7760 | HZ 7280 | HZ 3800 |
  |---|---|---|---|
  | Butterworth 8, 60 dB | 7760 | 7200 | 3600 |
  | Chebyshev II 8, 60 dB | 7840 | 7320 | 3760 |
  | elliptic 6, 0.1 dB, 60 dB | 7880 | 7360 | 3800 |
  | FIR Kaiser 80 dB, 200 Hz | 7800 | 7320 | 3840 |

- The trailing silence can grow by one hop (10 ms): a sound that fades out loses its high
  frequencies, so its last frames fall below the threshold one hop earlier (noise burst,
  1000 Hz, every design: 0.35 -> 0.36 s; unchanged at 3800 and 7280 Hz).
- The loudness goes down by the energy removed above HZ (ASVspoof 2019 LA_E_5849185 after
  `--gain -1`, `--lowpass 3800`: -20.013 -> -20.066 dBFS, bandwidth 8000 -> 3720 Hz, silence and
  number of samples unchanged).
- Overshoot: the ASVspoof 2019 files are normalised to full scale (200 of 200 sampled eval
  files have a peak of 1.0); with the default design 92 of them clip after `--lowpass 3800`
  and 89 after `--lowpass 7280`, so these runs stop with the clipping error. In-the-Wild
  (median peak 0.32) is not affected. (Measured once on a random sample of 200 files per
  dataset with a script, not a test; the clipping of LA_E_5849185 is tested.)

## [0.4.0] - 2026-11-22

### Added

- `--trim {start,end,both}`: remove the silence at the start, the end or both (`trim_silence`).
  Samples are only removed, never changed (no fade, no padding, no resampling).
  - Options, only allowed together with `--trim` (otherwise exit code 2): `--keep S` (seconds
    of silence to keep on each trimmed side, default 0.0, >= 0), `--trim-threshold-db`
    (default -30.0, < 0), `--trim-frame-ms` (default 25.0) and `--trim-hop-ms` (default 10.0);
    the defaults are the stage 2 settings (`features/config.py`). Values out of range are
    refused by the CLI with exit code 2 (`validate_trim_params`); Python callers get an error
    row.
  - `--trim-frame-ms` and `--trim-hop-ms` must be a whole number of samples at 16 kHz (e.g.
    25 ms = 400 samples): `find_speech_bounds` turns milliseconds into samples with
    `int(librosa.time_to_samples(ms / 1000, sr))`, which cuts off decimals (25.1 ms -> 401
    samples) and, through float rounding, even gives one sample less for some whole values
    (62.5625 ms -> 1000 instead of 1001). Such values are refused, so no rounding rule is
    needed anywhere.
  - Silence is found exactly as in stage 2: `find_speech_bounds` (the function
    `measure_silence` uses) with the same arguments gives `start` (first sample of the first
    non-silent frame) and `end` (one past the last non-silent frame). With
    `keep = round(keep_s * 16000)` samples: `cut_start = start - keep` and
    `cut_end = end + keep`; the output is `input[cut_start:cut_end]` (the last `keep` seconds
    of the leading silence and the first `keep` seconds of the trailing silence stay).
  - A side whose silence is <= keep is not changed and gives a warning, e.g.
    `no-op: leading silence 0.4 s <= keep 0.5 s` (seconds written exactly). If no side
    changes, the output has exactly the input samples and status `ok`.
  - A recording with no sound above the threshold (all silence; with a threshold relative to
    the loudest frame this means all zeros) is an error, no file is written.
- Warnings: the checks in `MODIFICATION_CHECKS` return a list of warnings (`check_trim`;
  `check_gain_clipping` returns none). `modify_file` returns them in `"warnings"`; the report
  joins them with `"; "` in the `warnings` column (`NONE` if there are none); the CLI prints
  each one as `audio-modifier: warning: ...` on stderr and still exits with 0.
- `MODIFICATION_PARAMETERS` and `PARAMETER_DEFAULTS` in `config.py`: the parameters of each
  modification and their defaults. `normalize_params(modification, params)` refuses
  parameters that do not belong to the modification, fills in the defaults (so the report
  shows the values actually used, also for Python callers), refuses missing required ones and
  converts the trim numbers to float. Report: a `--trim` row has all five trim columns
  (`trim_position`, `trim_keep_s`, `trim_threshold_db`, `trim_frame_ms`, `trim_hop_ms`) filled,
  the other parameter columns are `NO_CHANGE`.

### Fixed

- A parameter of another modification (e.g. `modify_file(..., "identity", {"gain_db": 1})`)
  crashed with a `TypeError`; it is now a clear `ValueError` before anything is processed.

### Notes: what --trim changes besides the silence (expected side effects)

- The number of samples and the duration go down by exactly the removed samples.
- The loudness (RMS of the whole recording, silence included) changes exactly to the loudness
  of the kept samples (removing silence makes the average louder).
- The measured silence on a trimmed side is `min(before, keep)` within one hop (10 ms): the
  frames of the measurement are centred on multiples of the hop from the new first sample.
  The other side keeps its samples and its measured silence, except when only the start is
  cut at a position that is not a multiple of the hop (160 samples): then the end of the sound
  is found on a shifted grid and the trailing silence can move by less than one hop (test
  signal, keep 0.0123 s: 0.2923125 -> 0.294625 s).
- If the trim settings differ from the stage 2 settings, the silence columns of the report
  (always measured with the stage 2 settings) do not show the trim exactly.
- Bandwidth can change. `measure_bandwidth` averages Welch spectra of 400-sample segments
  every 160 samples, starting at the first sample. All-zero segments only change the divisor
  of the average, so removing them changes nothing; but the segments around the start and
  the end of the sound change with the cut, and noise in the removed silence takes its
  spectrum with it. Test signal (tones at 440, 1000 and 3000 Hz, 0.4 s before and 0.29 s after
  them), `--trim both`, bandwidth in Hz (`test_bandwidth_table`):

  | silence | before | keep 0 | keep 0.07 | keep 0.0123 |
  |---|---|---|---|---|
  | zeros, tones start/end with a 20 ms ramp | 3080 | 3080 | 3080 | 3080 |
  | zeros, tones start/end abruptly | 4440 | 4320 | 4440 | 4560 |
  | white noise at -45 dBFS | 7960 | 3080 | 3080 | 3080 |
  | white noise at -50 dBFS | 3080 | 3080 | 3080 | 3080 |
  | white noise at -60 dBFS | 3080 | 3080 | 3080 | 3080 |
  | white noise at -80 dBFS | 3080 | 3080 | 3080 | 3080 |

  An abrupt start or end is a broadband step, so the segments around it carry high
  frequencies, and which of them are averaged depends on the cut. Noise at -45 dBFS made the
  spectrum reach 7960 Hz; trimming removes it (70 ms of kept noise is not enough to keep it
  above -50 dB). Weaker noise does not reach -50 dB below the maximum and does not matter.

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
