# Changelog of audio-modifier

All notable changes to `audio-modifier` (the package `src/audio_modifier/`) are documented in
this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this program follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change an output file (a modification, a filter, a default value, a codec
setting or an output format) needs a new version in `src/audio_modifier/__init__.py` and an
entry in this file, so every output can be traced back to the version that wrote it.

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
