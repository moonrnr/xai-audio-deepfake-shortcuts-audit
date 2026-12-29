# Changelog of wash-fine-tuning

All notable changes to `wash-fine-tuning` (the package `src/wash_fine_tuning/`) are documented in
this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this program follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change a score, a map or a measured time (the model loading, the recordings,
the input, the Grad-CAM layer, the timed methods, the warm-up) or a column or value of the result
files needs a new version in `src/wash_fine_tuning/__init__.py` and an entry in this file, so every
result can be traced back to the version that wrote it.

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
