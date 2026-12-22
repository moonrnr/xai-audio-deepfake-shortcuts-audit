# Changelog of main-study-explainer

All notable changes to `main-study-explainer` (the package `src/main_study_explainer/`) are
documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this program follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change a map (the STFT, the grid, a background, a method, the seed) or a
column or value of the map files needs a new version in `src/main_study_explainer/__init__.py`
and an entry in this file, so every map can be traced back to the version that wrote it.

## [0.1.0] - 2026-12-22

### Added

- **Settings** (`config.py`): STFT with `N_FFT = 512` (257 bins of 31.25 Hz), `HOP_LENGTH = 160`
  (10 ms), periodic Hann window, centered frames, zeros at the edges; grids `main`
  (0.1 s x 500 Hz) and `fine` (0.05 s x 250 Hz), with 10 times longer time steps for
  `sonics_120s` (`TIME_FACTOR`); `NOISE_LEVEL_DB = THRESHOLD_DB - 10` (-40 dB with the
  threshold -30 dB of `features/config.py`); `RANDOM_STATE = 4`. `MODELS` and `SAMPLE_RATE_HZ`
  are taken from `main_study_scorer.config`.
- **STFT** (`spectrogram/compute_stft.py`, `spectrogram/invert_stft.py`): complex128 STFT of
  shape (257, 1 + samples // 160) with librosa, computed in float64, and its inverse to a given
  length (round trip without changes: max difference 1e-16 to 7e-15 on the 10 pilot recordings
  of notebook 14a).
- **Grid** (`grid/make_grid.py`, `grid/cell_slices.py`): integer edges of the cells in bins and
  frames (and in Hz and seconds); rows = frequency bands from low to high (16 main, 32 fine; the
  Nyquist bin belongs to the last band), columns = ceil(samples / samples per cell), the frames
  after the last full step belong to the last column (main: 64,600 samples -> 16 x 41,
  80,000 -> 16 x 50, 1,920,000 with `sonics_120s` -> 16 x 120); a cell that is not a whole
  number of bins and frames raises `ValueError`. `cell_slices` gives the slices of one cell,
  for NumPy and torch alike.
- **Cells** (`grid/map_to_grid.py`, `grid/replace_cell.py`): sum of an STFT-shaped map in every
  cell (the sum is kept); copy of an STFT with one cell taken from the background STFT.
- **Backgrounds** (`background/loudest_frame_rms.py`, `background/input_divisor.py`,
  `background/make_background.py`): `zeros` or white Gaussian `noise` with the length of the
  model input (`prepare_input`), drawn once with `RANDOM_STATE` for the full input (it does not
  repeat with a repeated short recording), with an RMS of exactly
  `loudest_frame_rms * 10 ** (NOISE_LEVEL_DB / 20)` (loudest 25 ms frame of the whole
  recording, measured with `librosa.feature.rms` as `librosa.effects.trim` does in
  `find_speech_bounds`), divided for SONICS by the same standard deviation as the recording; a
  recording of only zeros raises `ValueError`.
- **Random map** (`maps/random_map.py`): values in [0, 1) in the shape of the grid, seeded with
  `RANDOM_STATE` and the bytes of the file_id (not `hash()`).
- Tests in `tests/main_study_explainer/`.
