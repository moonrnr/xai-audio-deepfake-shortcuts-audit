# Changelog of main-study-scorer

All notable changes to `main-study-scorer` (the package `src/main_study_scorer/`) are documented
in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this program follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change a score (a model, its loading, a mode, the reading of the audio, a
determinism setting) or a column or value of the score files needs a new version in
`src/main_study_scorer/__init__.py` and an entry in this file, so every score can be traced back
to the version that wrote it.

## [0.5.0] - 2026-12-21

### Added

- **SONICS SpecTTTra-α** of `awsaf49/sonics` (Rahman et al.) at commit
  `9156ffad151f797c71556923c4a02fa01fa8fc91`, in two variants with the same code and different
  Hugging Face checkpoints: `sonics_5s` (folder `05_sonics_5s`) and `sonics_120s` (folder
  `06_sonics_120s`); dataset `05_sonics` only (300 fake songs, label `fake` in the 12a list,
  8 runs of the runner reports); default `--model-repo` `/workspace/repos/sonics`; normal git
  commit check as for AASIST / RawNet2 (no patches):
  - checkpoints (downloaded by `setup_runpod.sh` l. 254-268; the revisions are in the config
    for documentation, not checked): `sonics_5s`
    `/workspace/weights/sonics/sonics-spectttra-alpha-5s/` (HF
    `awsaf49/sonics-spectttra-alpha-5s`, revision `d30e3553a5ab08a171bdffdbbd2d792ac7970d65`),
    `pytorch_model.bin` SHA-256
    `bc816c92de53936a0de519e88f54337ef3a6df13731b17d69c84a85f95f4db2e`, `config.json` SHA-256
    `92d133b34b6de96988fb6f516883b7f08adb0456a4d0676598fb1b996d25e828`; `sonics_120s`
    `/workspace/weights/sonics/sonics-spectttra-alpha-120s/` (HF
    `awsaf49/sonics-spectttra-alpha-120s`, revision `094b32a5545098a71c113f6ae9d5c55310564268`),
    `pytorch_model.bin` SHA-256
    `082df7e387041b654315656efb891c07f831dcb01f9c047b74d33b2777a8373b`, `config.json` SHA-256
    `3d89514e687194691661af57a9df0077f60d46a92480ad91840375e8ba2315b9`; both files are checked
    at the start, a mismatch stops the program; `--weights` is refused (exit 2);
  - only mode `original` (the model always sees one window); `--mode full` is refused (exit 2)
    with the reason; `--dataset all` means `05_sonics`; a speech dataset is refused;
  - **input** as the authors at evaluation (`AudioDataset.crop_or_pad` with
    `random_sampling=False`, `sonics/utils/dataset.py` l. 38-60, `test.py` l. 88; then
    `normalize="std"`, l. 75-76), copied as pure functions (`audio/sonics_crop_or_pad.py`,
    `audio/sonics_std_normalize.py`, tested bit for bit against a copy of the authors' code):
    longer recordings give **one window of `max_len` samples starting at
    `int((len - max_len) / 4 * 3)`** (at 3/4 of the surplus, not the first `max_len` samples),
    shorter ones are **zero-padded at the end**; then division by `max(std, 1e-6)`. `skip_time`
    is off (`config.json`), not applied. `max_len` = 80,000 / 1,920,000 (`config.json`;
    `max_time * sample_rate`, `sonics/utils/config.py` l. 12), also checked against the loaded
    config. The authors divide in place; the scorer returns a new array (same values), so the
    recording read by the scorer is never changed (the crop can return a view of it);
  - audio read with soundfile as float32, as for the other models. The authors use
    `librosa.load(path, sr=None)` (`dataset.py` l. 64), which does not resample; our files are
    16 kHz mono WAV float, the rate of the config, so there is no resampling in either case
    (not checked by running both readers);
  - **the window depends on the length of the recording**: in the trim run the 5 s model hears a
    slightly different part of the song, and for the 120 s model some recordings change from
    "cropped / exactly 120 s" to "zero-padded" (from the runner report, column
    `num_samples_after`: 147 of 300 recordings are shorter than 120 s in the other runs, 175 in
    `trim_both`, i.e. 28 recordings of exactly 120 s become shorter). This is the authors'
    method and is kept on purpose;
  - loaded as `HFAudioClassifier.from_pretrained` does for a local folder (`hf_model.py`
    l. 31-44): `HFAudioClassifier(config.json)`, `torch.load(..., weights_only=True)` (explicit;
    `from_pretrained` leaves it to the torch default), **`load_state_dict(strict=False)` as the
    authors**; `missing_keys` and `unexpected_keys` are printed in the start output, the scorer
    does not stop on them (on the pod both were empty for both checkpoints). The package
    `sonics` (editable install) must be imported from `--model-repo`, otherwise the program
    stops (the checked commit must be the code that runs);
  - **float32, no autocast**: the authors evaluate with mixed precision
    (`environment.mixed_precision` true in `config.json`; `train.py` l. 161-163; the mel
    spectrogram is float32 there too, `feature.py` l. 65-70); the scorer keeps float32 like the
    other models. Small numerical difference, not a different method;
  - one file at a time, `no_grad`, evaluation mode; after the forward pass every submodule must
    still be in evaluation mode and the output must have shape (1, 1), otherwise
    `RuntimeError` (in the determinism check this stops the program). `TIMM_FUSED_ATTN` is not
    set: timm's fused attention may change the last digits; repeatability is covered by the
    determinism check at the start;
  - **scores**: one raw logit of class "fake" (`num_classes` 1; fake = 1, `data_split.py`
    l. 10-14; the authors apply a sigmoid and threshold 0.5, `train.py` l. 171-177) in
    **`score_spoof`**; **`score_bonafide` is empty**. Higher `score_spoof` = more likely
    AI-generated, the **opposite direction** to `score_bonafide` of the speech models. The
    determinism check compares both values (the empty one too); resume and the summary do not
    read scores;
  - log values (columns unchanged): `weights_sha256` =
    `"<pytorch_model.bin SHA-256>+<config.json SHA-256>"`, `model_repo_commit` = the commit.
- `audio/prepare_input.py`: the input of each model; SONICS as above, the other models
  `fit_length` with the same arguments as before.
- New files: `audio/prepare_input.py`, `audio/sonics_crop_or_pad.py`,
  `audio/sonics_std_normalize.py`, `models/sonics/__init__.py`, `models/sonics/load_sonics.py`,
  `models/sonics/predict_sonics.py`.

### Changed

- `--mode`: the default is every mode of the model (speech models: `original full` as before;
  SONICS: `original`). `--weights`: the refusal and `--help` give the reason per model
  (`weights_note` in the config; the wav2vec message is unchanged).
- `check_determinism` takes the model name instead of the input length; it and `score_dataset`
  call `prepare_input` instead of `fit_length`. AASIST, RawNet2, `wav2vec_la` and `wav2vec_df`
  are scored exactly as in 0.4.0 (same function, same arguments, same checks).
- Checked on this computer without torch: tests (`tests/main_study_scorer/`, 168 tests); the SONICS models
  have not been run yet (to do on the pod).

## [0.4.0] - 2026-12-21

### Added

- **wav2vec 2.0 + AASIST** of `TakHemlata/SSL_Anti-spoofing` (Tak et al.) at commit
  `4acaa61dcef5f7610f43aa4d0b29c4559b970cd2`, in two variants with the same model code and
  different fine-tuned weights: `wav2vec_la` (folder `03_wav2vec_la`) and `wav2vec_df` (folder
  `04_wav2vec_df`); the four speech datasets, modes `original` and `full`; default
  `--model-repo` `/workspace/repos/SSL_Anti-spoofing` for both:
  - weights (SHA-256 checked on the pod): `wav2vec_la`
    `/workspace/weights/ssl_anti_spoofing/LA_model.pth`, SHA-256
    `bd6f36097259fe54e7004eb983651e5304d807be81156dbd04faccb70d91e10c`; `wav2vec_df`
    `/workspace/weights/ssl_anti_spoofing/Best_LA_model_for_DF.pth`, SHA-256
    `1cf904f1d84c867c278cd42161df5367939d61cc28bfefd239bc995af59c2804`;
  - **XLS-R 300M**, shared: the authors' `model.py` l. 24 loads `xlsr2_300m.pt` from the current
    folder, so the scorer checks the SHA-256 of `<model-repo>/xlsr2_300m.pt` (the file the code
    opens; on the pod a symlink to `/workspace/weights/xlsr/xlsr2_300m.pt`, made by
    `setup_runpod.sh`), `b08927597f2c9eb2ebd7dcc3ac78ee4b5f6021cbac4b3a6c5a9deec445d80ed9`;
    both files are checked at the start, a mismatch stops the program;
  - `--weights` is refused for these models (argparse error, exit 2): the XLS-R path is fixed
    by the authors' code, so the option could move only half of the weights;
  - built as in `main_SSL_LA.py` l. 240-249 / `main_SSL_DF.py` l. 238-247: `Model(None, device)`
    (the args are not used, `model.py` l. 433-504) with the **current folder temporarily set to
    the repository** (switched back in `finally`, also on an error); nothing else depends on the
    current folder (the prediction reads no file; the smoke test `test_models.py` scores after
    switching back). The authors' code is not changed. `fairseq` is imported normally (editable
    install of the bundled copy on the pod), no `sys.path` change;
  - moved to the device right after it is built; fine-tuned weights loaded with
    `weights_only=True` and `strict=True`; a `module.` prefix (DF training with
    `nn.DataParallel`, `main_SSL_DF.py` l. 240) is removed only if every key has it, as in the
    smoke test; evaluation mode;
  - **training-mode trap**: `extract_feat` (`model.py` l. 34-37) moves the wav2vec 2.0 part and
    switches it to training mode (dropout on) if the input has another device or dtype. The
    input is a float32 tensor on the device of the model; before the model runs the scorer
    checks that its device and dtype equal those of the wav2vec 2.0 part, and after it runs
    that this part is still in evaluation mode; otherwise `RuntimeError` (in the determinism
    check this stops the program). Not covered by a test (needs torch);
  - mode `original`: the authors' `pad()` (`data_utils_SSL.py` l. 47-54, cut 64,600, l. 92) is
    the same code as the `pad()` of AASIST, so `fit_length` is reused (test with a copy of the
    authors' function). RawBoost is used only in training (`Dataset_ASVspoof2019_train`, l. 77;
    not in `Dataset_ASVspoof2021_eval`, l. 98-104). Mode `full`: the whole recording; the AASIST
    back-end keeps 42 frequency rows for any length (`pos_S`, l. 473; no pooling in
    `Residual_block`, l. 428 commented out), so the limit is >= 3 XLS-R frames, i.e. **1,040
    samples** with the standard wav2vec 2.0 convolution layers (derived, not run; the layers
    of `xlsr2_300m.pt` were not read). The shortest recording has 7,040 samples;
  - **scores**: `score_bonafide` / `score_spoof` = the **raw logits** (`nn.Linear` without
    softmax, `model.py` l. 504, 595-597) of class 1 (bona fide) / class 0 (spoof); the authors'
    score is class 1 (`main_SSL_LA.py` / `main_SSL_DF.py` l. 61; bona fide = 1,
    `data_utils_SSL.py` l. 29); higher `score_bonafide` = more likely real. The authors score
    batches of 10 (LA) / 14 (DF) without `no_grad`; the scorer uses one file and `no_grad`;
  - GPU memory in mode `full` (estimate, not run): longest recording 352,512 samples (22.0 s,
    `04_in_the_wild`; 01-03 at most 134,749); XLS-R attention about 78 MB per layer, the
    temporal graph about 34 MB, far below 24 GB. A CUDA out-of-memory error stays an error row
    and the scoring goes on (unchanged);
  - same determinism settings and start checks (including the determinism check) as AASIST.
- **Check of the patched repository** (these two models only, `provenance/check_patched_repo.py`):
  the bundled fairseq is patched on the pod by `setup_runpod.sh` (torch >= 2.6:
  `weights_only=False`; NumPy >= 1.24: `np.float` / `np.int`). (a) the commit with git;
  (b) `git status --porcelain --untracked-files=no` must list exactly the four files of
  `config.SSL_MODEL["patched_files"]` with status M (another file, a missing or deleted one
  stops the program); (c) without git, the content: per file plain texts that must be present
  and texts that must not be present (`provenance/check_patches.py`); the scorer stops with
  the file and the text. A folder without git stops the program (for the other models it is a
  warning). The texts were checked on the unpatched local clone (tests).
- Log values of these models (columns unchanged): `weights_sha256` =
  `"<fine-tuned model SHA-256>+<XLS-R SHA-256>"`, `model_repo_commit` =
  `"4acaa61dcef5f7610f43aa4d0b29c4559b970cd2+patch"`.
- New files: `provenance/git_modified_files.py`, `provenance/check_patches.py`,
  `provenance/check_patched_repo.py`, `models/wav2vec/__init__.py`,
  `models/wav2vec/load_wav2vec.py`, `models/wav2vec/predict_wav2vec.py`,
  `tests/main_study_scorer/test_patches.py`.

### Changed

- AASIST and RawNet2: scored exactly as in 0.3.0 (same code path, git check, `--weights`); only
  `--help` of `--weights` names the models where it is not available. `fit_length`: docstring
  only.
- Checked on this computer without torch: tests (`tests/main_study_scorer/`, 93 tests); both
  wav2vec models stop on the missing default weights file; the patched-repository check stops
  on the unpatched local clone (no modified files); AASIST still stops at the import of torch;
  RawNet2 with wrong `--weights` stops on the SHA-256. The wav2vec models have not been run
  yet (to do on the pod).

## [0.3.0] - 2026-12-20

### Changed

- **One subfolder per model** for the score and log files: `<scores-dir>/<folder>/` with
  the file names unchanged (`<model>_<dataset>.csv`, `<model>_<dataset>_scorer_log.csv`); the
  folder is `config.MODELS[model]["folder"]`: `01_aasist`, `02_rawnet2`. Resume, the header
  check at the start and `--limit` use these paths (`score_csv_path`, `log_csv_path`); the
  folder is created with the first row. The columns of both files are unchanged.
- **Weights path per model** (`provenance/weights_path.py`): `config.MODELS[model]["weights"]`,
  inside `--model-repo` if relative (AASIST: `<model-repo>/models/weights/AASIST.pth`, as
  before) or as it is if absolute (RawNet2), or the new `--weights PATH`. The SHA-256 is always
  compared with the value of `config.MODELS` for the chosen model, also with `--weights`, so the
  option changes only where the file is, never which weights are used (said in `--help`).
- `load_model` and `load_aasist` take the weights path. AASIST is loaded and scored exactly as
  in 0.2.0 (same code, config, weights file, modes, input preparation and determinism settings).
- `--help`: `--model` has `aasist` and `rawnet2`; `--model-repo` lists the default of each
  model; `--scores-dir` names the subfolders.

### Added

- **RawNet2**, the ASVspoof 2021 DF baseline (B04) of `asvspoof-challenge/2021` at commit
  `9b33f5eca887bd3bf629e3fb79428cd9bb7ac972`, on the four speech datasets, modes `original` and
  `full`:
  - code: `<model-repo>/DF/Baseline-RawNet2/model.py` and `model_config_RawNet.yaml` (key
    `model`); these files are symlinks to `LA/Baseline-RawNet2/`. Default `--model-repo`
    `/workspace/repos/asvspoof2021`;
  - built as in `DF/Baseline-RawNet2/main.py` l. 147-150, 184: `RawNet(config, device)`; the
    yaml is read with `yaml.safe_load` (the authors' `yaml.load` without a `Loader` fails in
    PyYAML 6; same result for this file); PyYAML is needed on the pod;
  - weights: `/workspace/weights/rawnet2/unpacked/pre_trained_DF_RawNet2.pth`, SHA-256
    `52d8ad5f524a0f600c7c876d7a157a8f06c44a03504d0b2795c852f5e42c9127` (unzipped from
    `pre_trained_DF_RawNet2.zip`, SHA-256
    `db0f3e4ba6fdba23752e6e57e1507cd5b3de344d6a36c9699d4439be142dfbf5`, for the docs only; the
    scorer checks the `.pth`); loaded with `weights_only=True` and `strict=True`, without
    removing a `module.` prefix, as `main.py` l. 192;
  - mode `original`: the authors' `pad()` (`LA/Baseline-RawNet2/data_utils.py` l. 42-49, cut
    64,600, l. 90) is the same code as the `pad()` of AASIST, so `fit_length` is reused with
    `input_samples` 64,600 (test with a copy of the authors' function). Mode `full`: the whole
    recording; the model accepts any length (`AdaptiveAvgPool1d` and the last step of the GRU,
    `model.py` l. 169, 254-255) from 3,211 samples: the first layer has 1,025 taps
    (`first_conv` 1024 made odd, l. 40-41, 156) and no padding (l. 26, 82), followed by 7
    max-poolings of 3 (l. 209 and one in each of the 6 residual blocks, l. 121, 140), so
    N - 1,024 >= 3^7 = 2,187; a shorter file is an error row (derived from the code, not run);
  - audio: read with soundfile as for AASIST. The authors read with `librosa.load(sr=16000)`
    (`LA/Baseline-RawNet2/data_utils.py` l. 92); our files are already 16 kHz mono WAV float,
    so librosa would not resample them; this was not checked by running both readers;
  - **scores:** `score_bonafide` / `score_spoof` = the output of `LogSoftmax` for class 1 (bona
    fide) / class 0 (spoof) (`model.py` l. 199, 258), i.e. **log-probabilities (<= 0), not
    logits** as for AASIST; the authors' score is class 1 (`main.py` l. 46-48); higher
    `score_bonafide` = more likely real;
  - same determinism settings and start checks (SHA-256, commit, determinism check) as AASIST.
- New files: `provenance/weights_path.py`, `models/rawnet2/__init__.py`,
  `models/rawnet2/load_rawnet2.py`, `models/rawnet2/predict_rawnet2.py`.
- Checked on this computer without torch: tests (`tests/main_study_scorer/`, 66 tests); the
  start checks for AASIST with the existing `01_aasist` files pass and stop at the import of
  torch; RawNet2 stops on the missing default weights file and on wrong weights given with
  `--weights` (SHA-256 of `AASIST.pth`); the local clone `external/asvspoof2021` is at the
  plan's commit. RawNet2 has not been run yet (to do on the pod).

## [0.2.0] - 2026-12-20

### Changed

- **Output format of the score files** (`<scores-dir>/<model>_<dataset>.csv`, name
  unchanged): exactly 9 columns, `mode, run, file_id, label, status, error, num_samples,
  score_bonafide, score_spoof` (`SCORE_COLUMNS` of `config.py`). Removed: `timestamp_utc`,
  `scorer_version`, `model`, `dataset`, `path`, `seconds`, `duration_s`, `input_samples`,
  `torch_version`, `cuda_version`, `cudnn_version`, `device`, `weights_sha256`,
  `model_repo_commit`. The model and the dataset are in the file name, the values that are the
  same for a whole run are in the new log file, and `duration_s` (`num_samples` / 16,000) and
  `input_samples` (64,600 in mode `original`, `num_samples` in mode `full`) follow from other
  columns. The time per file (`seconds`) is no longer written. Scores are still raw, without
  rounding and without a decision column.
- **Resume key:** `(mode, run, file_id)` in the score file of one model and dataset, in place
  of `(model, mode, path)`. The rule is the same: a key with an `ok` row is skipped, error rows
  are scored again; the new row is appended after the old error row, which stays in the file.
- **Old format:** a score or log file with another header (e.g. a score file of 0.1.0) stops
  the program at the start, before the model is loaded (`check_csv_header`), so two formats are
  never mixed in one file.
- `--help`: the epilog names the new resume key and the header check; `--scores-dir` holds
  the score and log files.

### Added

- **Log file** per model and dataset next to the score file,
  `<scores-dir>/<model>_<dataset>_scorer_log.csv` (`LOG_COLUMNS` of `config.py`): one row per
  dataset every time the scorer is run, with `started_utc`, `finished_utc` (UTC, ISO 8601,
  seconds), `scorer_version`, `model`, `dataset`, `modes` (e.g. `original full`),
  `torch_version`, `cuda_version`, `cudnn_version`, `device`, `weights_sha256`,
  `model_repo_commit`, `determinism_check` (`ok`; a failed check stops the program as before)
  and `n_scored`, `n_skipped`, `n_errors` (rows of this dataset in this run, the sum over the
  modes of the console summary). A resumed run adds a second row.
- The log row is written also when the scoring of a dataset stops early (an exception or
  Ctrl+C), with `finished_utc` = the time of the stop and the counts until then; such a row is
  recognised by `n_scored + n_skipped + n_errors` smaller than the rows of the run (number of
  files x number of modes).
- New functions: `output/check_csv_header.py`, `log/log_csv_path.py`, `log/build_log_row.py`,
  `log/append_log_row.py`.

### Unchanged

- The scoring itself: models, modes, input preparation (`read_audio`, `fit_length`),
  determinism settings and check, and the checks at the start (repo root, inputs, audio files,
  SHA-256 of the weights, commit of the model repository).
- Checked on this computer without torch: tests (`tests/main_study_scorer/`, 54 tests); an
  old-format score file and a log file with another header stop the program at the start. The
  model has not been run with this version yet (to do on the pod).

## [0.1.0] - 2026-12-19

### Added

- **Scoring of the main study** (`docs/experiment_plan.md`, sections 2 and 7, step 2) with one
  detector per command; first model: **AASIST** (`clovaai/aasist`, `AASIST.pth`), on the four
  speech datasets (2019 LA, 2021 LA, 2021 DF, In-the-Wild); SONICS is not scored by AASIST. No
  EER or other analysis: only the scores.
- Command (from the repo root, on the pod):
  `PYTHONPATH=src python -m main_study_scorer --model aasist --mode original full --dataset all --audio-dir DIR --model-repo DIR`.
  Flags: `--model`, `--mode` (one or both, default both), `--dataset` (repeat or `all`),
  `--audio-dir` (replaces `outputs/main_study/modified_files` of the report paths),
  `--model-repo` (default `/workspace/repos/aasist`), `--recordings`, `--reports-dir`,
  `--scores-dir` (default `results/main_study/main_study_scorer_output/`), `--device`
  (default `cuda`), `--limit N` (trial: first N recordings per label, needs another
  `--scores-dir`), `--version`.
- **Input list** from the runner reports (`main_study_runner` 1.0.0): every `ok` row; for a
  codec run the decoded `.wav` next to the `.mp3` / `.m4a` (`decoded_path`); the label from the
  list of notebook 12a; order: runs of `RUNS` (identity first), then the list of recordings.
- **Modes:** `original` = the authors' `pad()` (first 64,600 samples, or a short recording
  repeated and cut to 64,600); `full` = the whole recording, batch of one, no cut, no repeat.
- **Audio:** the WAV float file is read as it is (soundfile, float32); a file that is not
  16 kHz, not mono or empty is an error of that file.
- **Model:** built once from the authors' `models/AASIST.py` and `config/AASIST.conf`, weights
  `models/weights/AASIST.pth` loaded with `weights_only=True` and `strict=True`, eval mode.
  `score_bonafide` / `score_spoof` = raw logits of class 1 / class 0 (higher `score_bonafide` =
  more likely real), written without rounding; no decision column.
- **Start checks** (exit code 1 before the model is loaded): run from the repo root; list of
  recordings and reports readable; every audio file found under `--audio-dir`; SHA-256 of the
  weights = the plan's value; git commit of `--model-repo` = the plan's commit without local
  changes of tracked files (`-dirty` stops the program; a folder without git only warns).
- **Determinism:** `set_determinism` (CUBLAS_WORKSPACE_CONFIG, deterministic algorithms with
  `warn_only`, cuDNN benchmark off and deterministic on, TF32 off, seed 0), `torch.no_grad()`,
  batch of one; at the start the first file is scored twice in every chosen mode and the program
  stops if the two scores are not exactly equal.
- **Output:** one CSV per model and dataset (`aasist_<dataset>.csv`), one row per file and mode,
  appended at once (the file is closed after every row); columns `SCORE_COLUMNS` of `config.py`
  (with `scorer_version`, `torch_version`, `cuda_version`, `cudnn_version`, `device`,
  `weights_sha256`, `model_repo_commit` in every row).
- **Resume:** a (model, mode, path) with an `ok` row is skipped; error rows are scored again by
  the same command.
- **Errors and progress:** an error of one file and mode is printed and written as an error row
  (`status = error`, empty scores), and the scoring goes on; a progress line every 100 files and
  a summary (scored / skipped / error per dataset and mode) at the end; exit code 1 if any file
  has an error.
- torch is imported only in `models/` (and in `cli.py` after the start checks), so the simple
  functions and their tests (`tests/main_study_scorer/`, 45 tests) work without torch.
- Checked on this computer without torch: the start checks with the real reports, the list of
  12a, the local audio files (13,200 files) and the local clone of AASIST (SHA-256 and commit
  equal to the plan) pass, and the program stops cleanly at the import of torch. The model has
  not been run yet (to do on the pod).
