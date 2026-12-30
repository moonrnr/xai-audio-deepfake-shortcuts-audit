# Changelog of wash-fine-tuning

All notable changes to `wash-fine-tuning` (the package `src/wash_fine_tuning/`) are documented in
this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this program follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change a score or a map (the model loading, the recordings, the input, the
methods and their settings) or a column or value of the result files needs a new version in
`src/wash_fine_tuning/__init__.py` and an entry in this file, so every result can be traced back
to the version that wrote it.

## [0.6.0] - 2026-12-30

Two new options of `python -m wash_fine_tuning` for Stage 5 (step 16, section 9). Without them the
scores, the maps, the files and the folders are the same as in 0.5.1 (Stages 1-3).

### Added

- **`--weights epoch_<k>.pt`**: a saved epoch of the training program instead of the weights of
  the authors. The model is built with the authors' code and weights first (SHA-256 checked as
  before), then the saved weights are loaded strictly (`model/load_saved_weights.py`). The program
  prints the strength, the epoch, the BatchNorm setting and the SHA-256 of the file.
- **`--backgrounds zeros noise`**: the backgrounds of IG and feature ablation (default both, as
  before; only with one of these maps). The maps of a recording come from `maps/map_jobs.py`, and
  the progress screen counts the same maps.
- **One folder, one set of weights**: maps that exist are skipped, so with `--weights` the folder
  of the model gets `weights.json` (the file and its SHA-256), and a later start with other
  weights stops before anything is changed (`output/check_weights_file.py`). Without `--weights`
  no `weights.json` is written; a folder with results and without it belongs to the weights of the
  authors, and `--weights` stops there too.

## [0.5.1] - 2026-12-30

The columns of `measurements.csv` change; the training, the scores and the maps do not.

### Added

- **Equal share in the measurement**: `measurements.csv` and the line on the screen have the
  mean equal share of bona fide and of spoof (`equal_share_bonafide_pct`,
  `equal_share_spoof_pct`): the silence share of a map with the same importance everywhere, the
  part of the time of the model input that is silent, as in notebooks 19c and 19d. It is computed
  once from the silent columns (`training/equal_share.py`) and is the same for every epoch.

### Changed

- The note of 0.3.0 about the repeatability is corrected to what is tested on the pod.

## [0.5.0] - 2026-12-30

The measurement on `dev_2000` before the training (epoch 0) and after every epoch (plan,
sections 8.2 and 8.3, step 9c). The training itself, the command `python -m wash_fine_tuning`, the
scores and the maps of Stages 1-3 do not change.

### Added

- **Option `--measure PATH.csv`** of the training (a setting of the run): a list of recordings
  of the subset `dev` with bona fide and spoof (e.g. `dev_2000`), measured in evaluation mode,
  mode original, before the first step from the weights of the authors and after every epoch
  (the order after an epoch: rows, model, measurement). With silence: score and silence share of
  the Grad-CAM map in one pass (`penalty_forward`); without silence (`trim_both`): only the score
  (`training/measure_recordings.py`, `training/measurement_data.py`; all inputs in memory).
- **Files** in `results/wash_fine_tuning/stage_4/<run>/` (`training/measure_epoch.py`,
  `training/measurement_rows.py`): `measurements.csv` (epoch, EER with silence, score distance,
  mean silence share of bona fide and of spoof, maps without importance, seconds), `dependence.csv`
  (EER without silence, changed decisions of bona fide and of spoof, number and %), and the values
  of every recording in `recordings_with_silence.csv` and `recordings_without_silence.csv`. The EER
  is `compute_eer_point`, the score distance `score_distance`, the changed decisions `score_pairs`
  and `changed_table` (bona fide above 0), as in notebooks 19b-19d.
- **The dependence stays hidden** during the choice of the penalty strength (section 8.3): the
  screen and the log show only the values of `measurements.csv`, and one line that
  `dependence.csv` is written and should be opened only after the penalty strength and the
  BatchNorm setting are chosen (the same sentence is in the help of `--measure`).
- **Restart**: `dependence.csv` is written last, so an epoch counts as measured when it is there;
  rows of epochs without a complete measurement are removed from the four files, and every saved
  epoch without a measurement (also epoch 0) is measured from its saved model in a second model.
- **`scripts/wash_fine_tuning/check_measurement.sh`** (with `check_measurement.py`): check on the
  pod in its own folders: the same scores and silence shares as `python -m wash_fine_tuning` and
  `mass_table` of notebook 19d (32 + 32 recordings), the same weights of a short training with and
  without the measurement, the time and the row of the measurement of epoch 0 on all 2,000
  recordings.

### Changed

- `training/batch_arrays.py` reads a chosen version of the recordings (`identity` or `trim_both`);
  `training/train_recordings.py` accepts the subset as a parameter (`train` for the training,
  `dev` for the measurement); `training/run_files.py` has the paths of the measurement files and
  general functions to keep and add rows.

## [0.4.0] - 2026-12-30

The training program of Stage 4 (plan, sections 8.1 and 8.2, step 9b), with its own command
`python -m wash_fine_tuning.training`. The measurement on `dev_2000` before the training and after
every epoch is the next step (9c). The command `python -m wash_fine_tuning`, the scores and the
maps of Stages 1-3 do not change.

### Added

- **`training/training_cli.py`**, **`training/parse_training_arguments.py`**: options `--recordings`,
  `--run` (name of the run), `--epochs` (always given), `--strength` (default 0 = no penalty),
  `--learning-rate` (0.00001), `--batch-size` (16), `--batchnorm` (`stored` = the mean values of
  the authors, default; `updated` = computed again), `--seed` (0), `--limit`, `--audio-dir`
  (default `/workspace/data/wash_fine_tuning/modified_files`), `--model-repo`, `--models-dir`,
  `--results-dir`, `--device`. All options except the folders and the device are the settings of
  the run (`settings.json`); a folder with a run of other settings stops the program.
- **`training/train_run.py`**: starts from the weights of the authors; loss = cross-entropy (spoof
  = 0, bona fide = 1, the order of the outputs) + strength x mean silence share of the batch
  (`penalty_forward`); with strength 0 no map is computed. Adam as the authors (betas 0.9 and
  0.999, weight decay 0.0001). Dropout on; BatchNorm `stored` = in evaluation mode, its weights
  still learn. All inputs are kept in memory.
- **Order and Dropout** (`training/epoch_batches.py`, `training/step_seed.py`): every recording
  once per epoch (also the last smaller batch), in an order that depends only on the seed and the
  epoch, and a seed of torch before every step; runs with and without the penalty get the same
  batches and the same Dropout.
- **Files** (`training/run_files.py`): after every epoch first its rows in
  `results/wash_fine_tuning/stage_4/<run>/steps.csv` (epoch, step, recordings, first file_id,
  cross-entropy, silence share, `empty_maps` = maps without importance, seconds), then the model
  `outputs/wash_fine_tuning/stage_4/<run>/epoch_<k>.pt` (model, optimizer, epoch, version,
  settings; written under a temporary name). The same command continues after the last saved
  epoch; rows of an epoch without a saved model are removed first.
- **Safety**: a map without any importance gets the share 0 with a safe denominator (no division
  by zero in the graph, so its gradient stays finite; `training/map_silence_share.py` marks it as
  empty), does not count in the penalty of its batch and is counted in `steps.csv`
  (`training/valid_mean.py`). A loss or a gradient that is not finite stops the program before the
  weights change, with exit code 1, and this epoch is not saved. Only recordings of the subset
  `train` are accepted (`training/train_recordings.py`).
- **`scripts/wash_fine_tuning/check_training.sh`** (with `check_training.py`): check on the pod with
  32 + 32 recordings of `train_5160`, 3 epochs, in its own folders
  (`outputs/wash_fine_tuning/check_training/<time>/`): the same first step with and without the
  penalty, a lower silence share with the penalty, a stopped run that continues with epoch 2,
  unchanged stored BatchNorm values, the same scores of a saved model loaded again. Both check
  scripts write their output also to a log file in `outputs/wash_fine_tuning/`.

### Notes

- Only 10 of the 175 parameter tensors of the authors' model are never used, so they get no
  gradient and never change in a training: `bn1.weight` and `bn1.bias` of `encoder.1` to
  `encoder.5` (272 of 85,306 values; `models/AASIST.py` l. 448-453, `Residual_block.forward`:
  `out = self.bn1(x)` is overwritten by `out = self.conv1(x)`). All other parameters, also the
  ones of the `HtrgGAT` layers, learn normally (on the pod 165 of 175 changed).

## [0.3.0] - 2026-12-30

The first part of the training of Stage 4 (plan, section 8.1, step 9a): the silence share of the
Grad-CAM map, computed so that the model can learn from it. No training loop, no saved model, no
measurement on `dev_2000` yet. The command, the scores and the maps of Stages 1-3 do not change.

### Added

- **`training/penalty_forward.py`**: one forward pass of a batch of model inputs (mode original,
  64,600 samples) gives the logits and the silence share (0 to 1) of the Grad-CAM map of every
  recording. Grad-CAM as captum's `LayerGradCam` in the explainer (score = logit bona fide - logit
  spoof, layer `encoder.5`, plus and minus kept, no ReLU); its gradient is computed with
  `create_graph=True`, so the share keeps its gradient. The input goes directly into the model,
  not through the STFT and back, so the maps differ very little from the explainer's. The mode of
  the model is set by the caller (in the training: Dropout on, BatchNorm as in section 8.4).
- **`training/grid_matrices.py`**: `coarse_to_grid` of the explainer as two fixed matrices and the
  mask of the empty cells (the same weights and the same empty cells), made once.
- **`training/map_silence_share.py`**: the share as `silence_share` of notebooks 19c and 19d (the
  part of the absolute importance on the grid that lies on silence, empty cells 0), the same code
  for numpy arrays and torch tensors.
- **`training/silent_columns.py`**, **`training/batch_arrays.py`**,
  **`training/penalty_matrices.py`**: the silent part of every grid column of a recording (also of
  every copy of a repeated recording, with the functions of 19c and 19d), measured once per
  recording without a gradient; the model inputs of a batch; the edges of the Grad-CAM cells
  (`grad_cam_edges`) and the grid main.
- **`scripts/wash_fine_tuning/check_penalty.sh`** (with `check_penalty.py`): check on the pod with
  8 + 8 recordings of `dev_2000`: the same map and share as the explainer, 20 steps with only the
  penalty lower the share, time and GPU memory of one training step. Nothing is saved.

### Notes

- `set_determinism` stays: `torch.use_deterministic_algorithms(True, warn_only=True)` allows the
  gradient of the gradient; an operation without a deterministic version would only give a
  warning, and the check prints each such warning once (none appeared on the pod). What is tested
  (checks of 0.4.0 and 0.5.0 on the pod, 64 recordings, 2-3 epochs): two equal runs gave identical
  weights; a restart or the measurement changed them by less than 2e-7. A long training is not
  tested, so this is not a statement that every training is repeatable bit for bit.

## [0.2.0] - 2026-12-29

One simple program for all stages: it runs only AASIST-L and knows no stages and no lists. The
command gives the list of recordings (a CSV file), the parts, the maps and the folders; every
stage has a short `.sh` script with its command. The lists come from notebook 19a
(`results/wash_fine_tuning/19a_wash_lists_output/`, with the configuration file `lists.csv`). The
scores and the Grad-CAM maps are computed exactly as in 0.1.0.

### Changed

- **Only AASIST-L**: `config.MODEL` and `config.MODEL_NAME` (`aasist_l`) replace `config.MODELS`;
  the option `--model` is removed. The name `aasist_l` stays in the rows and in the paths.
- **`--recordings PATH.csv`** (required, replaces list D): any list with the columns `dataset`,
  `file_id` and `label` (`inputs/read_recordings.py`: labels bonafide / spoof, no recording twice),
  e.g. a list of notebook 19a. Every recording is read from the folder of its own dataset
  (`<audio-dir>/<dataset>/<version>/`).
- **`--parts`** (was `--part`, now required): `scores` and `maps`. **`--output-dir`** is required
  (no default); **`--raw-dir`** is needed only with the part `maps`.
- Options can no longer be shortened (`allow_abbrev=False`), so an old command with `--model`
  stops instead of being read as `--model-repo`.
- **`--limit N`**: the first N recordings per dataset and label of the list (`select_recordings`
  of `main_study_runner`), in every part (was: per label of list D).
- **Score file:** new column `dataset` after `model` (`config.SCORE_COLUMNS`).
- **Paths:** `output/result_paths.py` (replaces `stage_1_paths`): `<output-dir>/aasist_l/`
  with `aasist_l_scores.csv`, `aasist_l_explainer_log.csv` and one folder per map
  (`<map>_<background>_main_original`); raw files in `<raw-dir>/aasist_l/<map folder>/`.
- The checks before the start: the WAV files of the given list (in both versions), the weights
  with the SHA-256, the commit, the determinism check on the first recording of the list.
- `recording_context` takes the dataset of the recording and also gives the score of every
  background (`score_background` of the map log, as in run 03).
- **`scripts/wash_fine_tuning/run_stage_1.sh`**: only the scores of AASIST-L for the list of
  Stage 1 (`eval_300`, taken from the row of stage 1 in `lists.csv`), 1200 rows in
  `results/wash_fine_tuning/stage_1/`; `test` = `--limit 2` (4 recordings, 16 rows) in its own
  folder and log. No raw folder.

### Added

- **`--maps`** (with the part maps): `grad_cam`, `ig` (200 steps) and `feature_ablation`; IG and
  feature ablation with the backgrounds zeros and noise (`config.MAP_JOBS`). The same settings,
  map names, folders (`output/map_folder.py`), map CSV and log columns as run 03; in the log IG
  has the method `ig_200`, and `convergence_delta`. Raw files only for Grad-CAM
  (`config.RAW_METHODS`). `maps/map_recording.py`: one map of any method (replaces
  `maps/grad_cam_recording.py`).
- `maps_part` prints one short line per recording (number, new maps, errors with their messages,
  seconds); everything goes to the log file of the script.
- **Protection of the old results** (`output/check_scores_file.py`): a score file with another
  header or with recordings that are not in the given list stops the program before anything is
  changed.
- `scripts/wash_fine_tuning/run_stage_2.sh` and `scripts/wash_fine_tuning/wash_progress.py`: a
  progress screen drawn again every few seconds by a second process that only reads files (the
  general parts come from `scripts/xai_maps/xai_progress.py`), and the summary at the end.

### Removed

- **The large AASIST** (`aasist` in `config.MODELS`): it was only used to check the code of
  0.1.0 against the main study.
- **The part `times`** (`times/`, `config.TIMES_PER_LABEL`, `TIMED_MAPS`, `WARM_UP_MAPS`,
  `TIME_COLUMNS`): the times of the maps are not measured any more.
- **List D and the old Stage 1**: `inputs/read_list_d.py`, `inputs/read_random_recordings.py`,
  `maps/grad_cam_recording.py`, `output/stage_1_paths.py` and the constants `DEFAULT_RAW_DIR`,
  `LIST_D_PATH`, `RANDOM_LIST_PATH`, `DATASET`, `LIST_D_PER_LABEL`, `FILE_ID_PREFIX`,
  `MAP_FOLDER`; the rules per model of 0.1.0 (`map_recordings`, `parts`) and the default of the
  result folder (`DEFAULT_OUTPUT_DIR`).

## [0.1.0] - 2026-12-29

First version: Stage 1 of `docs/wash_fine_tuning_plan.md` (is there anything to wash?). It only
runs the models and writes files; no EER and no analysis (these are steps of notebook 19a).

### Added

- **Two models** (`config.MODELS`): `aasist_l` (the studied model) and `aasist` (the large
  AASIST, only to check the new code against the results of the main study). Both are built by
  `model/load_aasist_model.py` with the authors' code (`models/AASIST.py`) and config
  (`config/AASIST-L.conf` or `config/AASIST.conf`): SHA-256 of the weights checked first, weights
  loaded strictly, evaluation mode. The scorer and explainer functions always get the name
  `"aasist"` (`config.EXPLAINER_MODEL`, same input, output and layer `encoder.5`); the real name is
  written into the paths and rows.
- **Part `scores`** (`scores/`): list D (the 300 recordings of `01_asvspoof_2019` of notebook 12a)
  in the versions `identity` and `trim_both` and the modes `original` and `full`: 1200 rows per
  model with `model, mode, version, file_id, label, num_samples, score_bonafide, score_spoof,
  score, status, error` (score = score_bonafide - score_spoof, not rounded).
- **Part `maps`** (`maps/`): Grad-CAM maps as in run 03 (layer `encoder.5`, explained score
  logit bona fide - logit spoof, grid `main`, mode `original`, version `identity`): 300 maps for
  `aasist_l`, the 50 random recordings of notebook 15a for `aasist`. The maps are computed by
  `main_study_explainer` 0.5.0 (`compute_map`), with its map CSV, raw `.npz` and log formats.
  A map that exists is skipped; an error of one map goes to the log and the program goes on.
- **Part `times`** (`times/`, only `aasist_l`): time of 9 maps per recording (Grad-CAM; IG with
  20, 50 and 200 steps; feature ablation; backgrounds zeros and noise) on the first 5 bona fide
  and 5 spoof random recordings of 15a (90 rows); two warm-up maps that do not count (Grad-CAM and
  IG with 20 steps); `torch.cuda.synchronize()` before the start and before the stop of the clock.
  Only the times are saved.
- **Resume**: the parts `scores` and `times` are finished only when their file has all rows with
  status `ok`; otherwise the whole part is computed again and the file is replaced (printed).
- **Checks before the start**: the project folder, list D (150 + 150, `LA_E_`), all files (300
  WAV files in `identity`, 300 in `trim_both`, config, weights), the commit of the authors'
  repository (`a04c9863f63d44471dde8a6abcb3b082b07cd1d1` without local changes); after loading:
  the number of parameters and the channels of `encoder.5` are printed, and the first recording
  is scored twice in both modes (`check_determinism` of the scorer; different scores stop it).
- **`--limit N`**: only the first N recordings per label in every part (short test); needs
  `--output-dir` and `--raw-dir` other than the defaults.
- **Summary** at the end: for every part the rows or maps that are ready, the expected number,
  the number of errors and the message of every error. Exit code 1 when a part is not complete.
- **Result files**: `results/wash_fine_tuning/stage_1/<model>/` (`<model>_scores.csv`,
  `grad_cam_main_original/*.csv`, `<model>_explainer_log.csv`, `aasist_l_map_times.csv`), raw
  results in `outputs/wash_fine_tuning/stage_1_raw/<model>/grad_cam_main_original/*.npz`.
- **`scripts/wash_fine_tuning/run_stage_1.sh`**: runs `aasist_l` (scores, maps, times) and then
  `aasist` (scores, maps) on the pod, with the settings at the top; `test` = `--limit 2` in its
  own folders and log; every command and everything printed goes to the screen and to
  `outputs/wash_fine_tuning/stage_1_run.log` (continued), which also holds the commit, the
  SHA-256 and the versions.
- Tests in `tests/wash_fine_tuning/`.
