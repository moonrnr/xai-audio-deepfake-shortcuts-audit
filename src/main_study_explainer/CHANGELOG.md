# Changelog of main-study-explainer

All notable changes to `main-study-explainer` (the package `src/main_study_explainer/`) are
documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this program follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change a map (the STFT, the grid, a background, a method, the seed) or a
column or value of the map files needs a new version in `src/main_study_explainer/__init__.py`
and an entry in this file, so every map can be traced back to the version that wrote it.

## [0.5.0] - 2026-12-25

Maps of the recordings after a modification (run 04: speech after `trim_both`, songs after
`lowpass_3000`). The old commands give the same options, audio files, maps, raw files and log
rows as before (`--variant` defaults to `identity`, `--raw-dir` to the old folder; `LOG_COLUMNS`
unchanged); no map of the earlier runs changes.

### Added

- **`--variant <run>`**: which version of the recordings is read, a run of the modification
  study (`identity`, `gain_-6`, `trim_both`, `lowpass_3000`, `resample`, the codec runs; the names
  come from `main_study_runner.config.RUNS`). `inputs/audio_file_path.py` takes the path from the
  runner (`output_path`; for a codec run its decoded WAV file, `decoded_path`):
  `<audio-dir>/<dataset>/<variant>/<file_id>.wav`. Everything else is as for identity: the same
  `prepare_input`, mode, noise background (measured on the file that is read), seed and grid.
  `--check-stft` and `--check-path` read the same file; `--check-stft` compares with the scorer
  row of that run (`scorer_score(..., run)`).
- **`--raw-dir DIR`**: folder of the raw results of `--save-raw` (default
  `outputs/main_study/main_study_explainer_raw`, as before; `run_map` used the fixed folder).
- **`variant.txt`** in the folder of the model (`output/check_variant_file.py`,
  `config.VARIANT_NAME`): written at the first start with a variant other than identity. A start
  with another variant than the folder has (a folder with maps but no file = identity) stops with
  `ERROR: ...` and exit code 1 before the model is loaded, so maps of two versions never mix.

### Changed

- The first printed line also gives the variant, e.g.
  `main-study-explainer 0.5.0: aasist, 215 recordings, variant trim_both`.

## [0.4.0] - 2026-12-24

Three additions before the main run. The old commands give the same maps, file names and log
rows as before (same options, same jobs; `LOG_COLUMNS` unchanged); no map of the pilot changes.

### Added

- **Method `feature_ablation`** (`methods/feature_ablation_map.py`, `grid/cell_mask.py`):
  captum `FeatureAblation` with its defaults; `feature_mask` = the number of the grid cell of
  every bin and frame (the same for the real and the imaginary part), `baselines` = the
  background as in occlusion. Unlike `Occlusion` (fixed windows) nothing is dropped: the
  Nyquist bin (256) belongs to the last band and the last SONICS frame (5 s: 500, 120 s: 12000)
  to the last column. One model run per cell (656 for speech, 800 for sonics_5s, 1,920 for
  sonics_120s) plus one. Own map name, so its own folders and files; the raw result
  (`--save-raw`) is the attribution of the real part (257 x frames) as captum gives it.
  `config.EXTRA_METHODS`: not part of `--method all`, which stays occlusion, ig, grad_cam
  (`config.METHODS` unchanged).
- **Several methods in one command**: `--method feature_ablation ig grad_cam`. One method and
  `all` work as before; `all` together with another method is an error.
- **`--ig-steps N`** (default 50 = `config.IG_DEFAULT_STEPS`, captum's default): sets `n_steps`
  of `IntegratedGradients`; the method of the integral stays Gauss-Legendre. With 50 steps the
  map name is `ig` as before; another number gets its own name (`methods/ig_map_name.py`, e.g.
  `ig_200`) in the folders, the raw files and the log (columns `method` and `map`), so it never
  replaces or skips the maps of 50 steps. `--ig-steps` other than 50 without the method `ig` is
  an error.
- **`--check-path`** (`check/check_path.py`): like `--check-stft` it only checks, saves one
  table (`<model>_check_path_<mode>.csv` in the folder of the model) and stops. For every
  recording and both backgrounds: the score of background + a * (recording - background) for
  a in `config.PATH_ALPHAS` (0, 0.001, 0.01, 0.1, 0.25, 0.5, 1), with the common forward
  function and the backgrounds of the methods. With zeros this is a quieter copy of the
  recording. Only numbers, no OK / problem.
- Tests (without torch): the mask (every bin and frame has a cell, bin 256 in the last band,
  656 / 800 / 1,920 cells, last frame in the last column), the IG map names, the command line
  (old commands give the same methods and jobs, several methods, wrong combinations).

### Changed

- The command line options moved unchanged from `cli.py` to `parse_arguments.py`, and the list
  of maps of a recording moved unchanged from `explain_recording` to `processing/map_jobs.py`,
  so both can be tested without torch.

## [0.3.0] - 2026-12-23

### Changed

- **Grad-CAM on the common grid** (`grid/coarse_to_grid.py`): a grid cell is now the mean of
  all coarse cells that overlap it, weighted by the length of the overlap in Hz and in seconds
  (before: the value of the coarse cell that contains the middle of the grid cell). The old
  rule dropped most values of a coarse map that is finer than the grid (SONICS frequency used
  16 of 128 mel bands, sonics_120s time 120 of 1,248 tokens, wav2vec time 41 of 67 steps,
  aasist frequency 13 of 23 rows) and counted some values twice where the coarse map is coarser
  (aasist and rawnet2 time 29 -> 41). A grid cell covered by less than half
  (`config.GRID_MIN_COVERAGE = 0.5`) stays NaN, so aasist 7,500-8,000 Hz stays empty (covered
  by 38 %, its layer ends at 7,692 Hz). Occlusion and Integrated Gradients do not use this
  function; their maps do not change.

### Added

- `grid/raw_to_coarse.py`: a saved raw Grad-CAM result (`.npz` of `--save-raw`) as the coarse
  map with its edges (the same as `grad_cam_edges`, without the model), so the grid can be made
  again on the Mac without torch.
- Tests of `coarse_to_grid` (finer raw = mean, coarser raw = weighted overlap, constant raw =
  constant grid, less than half covered = NaN) and of `raw_to_coarse`; the two tests of the
  middle rule are replaced.

### Pilot maps made again

- The 12 Grad-CAM maps of the pilot run (4 speech models x 2 recordings, 2 SONICS models x
  time and frequency) in `results/main_study/main_study_explainer_output/` were written again on
  the Mac from the raw `.npz` files of the 0.2.0 run (`raw_to_coarse` -> `coarse_to_grid` ->
  `write_map_csv`), without the pod and without torch. Before that, the old rule applied to the
  same `.npz` files gave the old 12 CSV files byte for byte. No other file in the folder
  changed (SHA-256 of all 70 files before and after).
- The logs were not changed: they record the run on the pod. `explainer_version` of these rows
  stays 0.2.0, and their `map_sum` belongs to the old maps of 0.2.0 (no chart uses this value).

## [0.2.0] - 2026-12-22

### Added

- **Command line** `python -m main_study_explainer` (`cli.py`, `__main__.py`): one model per
  run; `--model`, `--method` (occlusion, ig, grad_cam, all), `--background` (zeros, noise, all),
  `--grid` (main, fine), `--mode` (original, full; SONICS only original), `--recordings`
  (default: the 10 pilot recordings of notebook 14a), `--audio-dir`
  (`<audio-dir>/<dataset>/identity/<file_id>.wav`), `--model-repo` and `--scores-dir` (defaults
  as in the scorer), `--output-dir`, `--save-raw`, `--check-stft`, `--limit`, `--device`.
  torch and captum are imported only inside the functions that need them (`--help` and the
  tests work without them). The model is loaded with the scorer's `load_model`,
  `weights_path`, `set_determinism` and `device_info`; the scorer's SHA-256 and git checks are
  not repeated (`--check-stft` compares the scores with the scorer's results).
- **Input of the methods**: `read_audio` -> `prepare_input` -> `compute_stft` (librosa) -> tensor
  (1, 257, frames, 2) float64 (`torch_model/stft_tensor.py`). One common forward function
  (`torch_model/stft_forward.py`, `make_forward.py`): complex -> `torch.istft` (same settings as
  `config.py`; length = model input) -> float32 -> model -> explained score (`model_score.py`):
  speech models logit bona fide - logit spoof (RawNet2: difference of the log-probabilities,
  equal to the difference of its logits), SONICS its logit "fake".
- **Occlusion** (`methods/occlusion_map.py`): `captum.attr.Occlusion`, window = one grid cell
  (bins, frames, 2), strides the same, baselines = background (zeros = captum's default 0,
  noise = STFT of `make_background`). **Known, very small difference:** captum steps the
  window from the start, so the Nyquist bin (256) is a window of its own (extra row) and for
  SONICS the frame after the last full step is one too (extra column); both are dropped, so the
  last band of the map covers bins 240-255 and the last SONICS column its first full step.
- **Integrated Gradients** (`methods/integrated_gradients_map.py`):
  `captum.attr.IntegratedGradients` with its defaults (50 steps), baselines = background,
  `return_convergence_delta=True`, only `internal_batch_size=1` (GPU memory of the 120 s songs);
  raw result = real + imaginary part (257, frames), map = `map_to_grid`.
- **Grad-CAM** (`methods/grad_cam_map.py`, `grad_cam_edges.py`): `captum.attr.LayerGradCam`
  with its defaults (signs kept), no background, computed once per recording; layers
  (`config.GRAD_CAM_LAYERS`, checked in the authors' code): aasist `encoder.5` (64 x 23 x 29,
  frequency rows = sinc filters 3r..3r+2 with edges `model.conv_time.mel`, up to 7,692 Hz),
  rawnet2 `block5` (time), wav2vec `encoder.5` (64 x 42 x 67, averaged over the 42 rows of
  learned features -> time), SONICS the temporal and spectral tokenizer convolutions (two maps
  `grad_cam_time` and `grad_cam_frequency`; mel bands with `grid/mel_band_edges.py`, HTK scale);
  time axis in equal steps over the model input. `grid/coarse_to_grid.py` gives every grid cell
  the value of the coarse cell that contains its middle; outside the coarse cells NaN (empty
  field in the CSV; later code must use `nansum` / `nanmean`).
- **Gradients**: cuDNN off for RawNet2 (GRU without cuDNN backward in evaluation mode) during IG
  and Grad-CAM, the other cuDNN flags kept (`torch_model/gradient_context.py`); wav2vec
  `feature_grad_mult` set to 1.0 after loading, the old value printed
  (`torch_model/prepare_for_gradients.py`); the wav2vec 2.0 part is checked not to switch to
  training mode.
- **Files**: one CSV per map in
  `results/main_study/main_study_explainer_output/<model folder>/<map>_<background>_<grid>_<mode>/<file_id>.csv`
  (Grad-CAM without background; first column `hz` = lower band edge, other columns = start of
  the time step in seconds); with `--save-raw` the raw result as float32 `.npz`
  (`np.savez_compressed`) with its axes in `outputs/main_study/main_study_explainer_raw/` (same
  subfolders); log `<model>_explainer_log.csv` with one row per map (`config.LOG_COLUMNS`,
  `map_sum` ignores NaN). A map file that exists is skipped (the raw file is written first), so
  the same command continues an interrupted run; an error of one map (also out of GPU memory)
  is logged with its message, the memory is freed and the run goes on; exit code 1 if there
  were errors.
- **`--check-stft`** (plan step 1.5, `check/`): only checks and stops. For every recording the
  explained score from the scorer's CSV (run identity; a warning and an empty column if it is
  missing), of the plain input (the scorer's predict function) and after STFT and back (the
  common forward function); OK = every difference <= 0.001 and the same decision. For the first
  recording captum Occlusion (noise, main grid) against `replace_cell` -> `invert_stft` ->
  predict for three cells where both cover the same bins and frames (first, middle, last but
  one row and column). Both tables are printed and saved as CSV in the folder of the model;
  last line `ALL OK` or the list of problems; exit code 1 if something is not OK.
- Tests (without torch): `coarse_to_grid`, `mel_band_edges`, map CSV written and read back, map
  paths, choice of recordings, scores of the scorer, `--help` without torch.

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
