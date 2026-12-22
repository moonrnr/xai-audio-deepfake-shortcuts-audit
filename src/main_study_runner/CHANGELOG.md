# Changelog of main-study-runner

All notable changes to `main-study-runner` (the package `src/main_study_runner/`) are documented
in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this program follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Any change that can change an output file (a run, its parameters, an output format, the
decoding of codec files, a folder or file name) or a column or value of the reports and runner
logs needs a new version in `src/main_study_runner/__init__.py` and an entry in this file, so
every output can be traced back to the version that wrote it.

## [1.0.0] - 2026-12-17

### Changed

- **First stable version**, used for the full run of the main study
  (`docs/experiment_plan.md`, section 3). No change of the program since 0.1.0 besides the
  version number: the same runs, parameters, folders, file names, decoding of codec files,
  resume, start checks, messages and runner log columns.
- Only the `runner_version` column of the runner log (and the output of `--version`) changes:
  `0.1.0` -> `1.0.0`. The reports of `audio-modifier` do not change.
- Evidence: the trial run on real recordings (`--limit 3`, notebook 12b) worked without any
  change: 288 runs and 153 decodes, all `ok`, 0 errors, 0 crashes, 43.5 s of steps in total;
  the estimate of the full run from it (`trial_estimate.csv`) is about 42 min one dataset after
  another and 19.1 GB. The synthetic check `check_main_study_runner_outputs.py compare` against
  the baseline of 0.1.0 shows no differences (same counts, output MD5s and report/log rows; the
  only difference without ignoring `runner_version` is that column).

## [0.1.0] - 2026-12-17

### Added

- **First version.** `python -m main_study_runner --recordings PATH.csv --dataset NAME|all`
  writes all modified files of the main study (`docs/experiment_plan.md`, section 3, step 1)
  with `audio-modifier` 1.0.0, called as a Python function (`modify_file_with_report`), not as
  a separate process. It runs from the repo root.
- **Runs** (`config.py`, `RUNS`): `identity`, `gain_-6`, `trim_both`, `lowpass_3000`,
  `resample` (4000 or 8000 Hz from the column `resample_via_hz` of the list of notebook 12a),
  `mp3_32`, `mp3_80`, `mp3_160`, `aac_24`, `aac_48`, `aac_96`. SONICS has no MP3 runs (8
  runs). In total 4 × 300 × 11 + 300 × 8 = 15 600 runs.
- **Codec files decoded to WAV float.** A codec run writes the `.mp3` / `.m4a` file of
  `audio-modifier` (output format `original`) and then a WAV float file with the same name next
  to it (`decode_codec_file`, with `decode_audio` and `encode_audio` of `audio-modifier`), so
  every run folder has exactly one `.wav` per recording.
- **Folders:** audio files in `outputs/main_study/modified_files/<dataset>/<run>/<file_id>.*`
  (`--output-dir`), the report of `audio-modifier` and the runner log of each dataset in
  `results/main_study/main_study_runner_output/<dataset>_report.csv` and
  `<dataset>_runner_log.csv` (`--reports-dir`).
- **Runner log:** one CSV row per step that was done (`modify` or `decode`), with the columns
  `timestamp_utc, runner_version, audio_modifier_version, ffmpeg_version, dataset, run,
  file_id, step, input_path, output_path, status, error, seconds, num_samples`; `status` is
  `ok`, `error` (an expected error of `audio-modifier`) or `crash` (any other exception, the
  runner goes on). Written with `append_report_row` of `audio-modifier`.
- **Resume:** a step is done only when its file exists and has an `ok` row (in the report for
  `modify`, in the runner log for `decode`) written with `audio-modifier` 1.0.0; a done step is
  skipped, any other is written again (a codec file written again also has its WAV decoded
  again). An interrupted run continues with the same command.
- **Checks before the start** (an error stops everything, exit code 1): run from the repo root,
  `audio-modifier` 1.0.0 installed, the list of recordings (columns, 300 recordings per dataset,
  no duplicates, `resample_via_hz` only 4000 or 8000), every input file exists, the headers of
  existing reports and runner logs. `--limit N` (first N recordings per label, a trial run)
  needs `--output-dir` and `--reports-dir` other than the default folders.
- **Summary** at the end (done / skipped / error / crash per dataset and step, time) and exit
  code 1 if any step had an error or a crash.
- **Layout:** `__init__.py`, `__main__.py`, `cli.py` and `config.py` in the top folder, the
  functions (one per file) in the subpackages `recordings/` (read and select the list), `runs/`
  (runs of a dataset, parameters of a run), `paths/` (output, decoded and report/log paths),
  `resume/` (done steps), `log/` (runner log rows, summary text) and `processing/` (one run of
  one recording, one dataset, decoding of codec files).
