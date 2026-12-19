# Changelog of main-study-scorer

All notable changes to `main-study-scorer` (the package `src/main_study_scorer/`) are documented
in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this program follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change a score (a model, its loading, a mode, the reading of the audio, a
determinism setting) or a column or value of the score files needs a new version in
`src/main_study_scorer/__init__.py` and an entry in this file, so every score can be traced back
to the version that wrote it.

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
