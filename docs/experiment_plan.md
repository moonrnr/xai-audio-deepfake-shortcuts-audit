# Experiment plan – modified recordings for the main study

The main study changes one feature of a recording at a time (loudness, silence, bandwidth,
codec) with `audio-modifier` (version 1.0.0, run on all drawn recordings by `main_study_runner`
1.0.0), scores the files with `main_study_scorer` (version per model: section 7, step 2) and
checks whether the scores and the decisions of the detectors change (decisions from a threshold
set in the analysis, section 6). The values below are the values of the main study.

## 1. Data

| dataset | subset | recordings | input format |
|---|---|---|---|
| ASVspoof 2019 LA | eval | 150 bona fide + 150 spoof | FLAC 16-bit |
| ASVspoof 2021 LA | eval | 150 bona fide + 150 spoof | FLAC 16-bit |
| ASVspoof 2021 DF | eval | 150 bona fide + 150 spoof | FLAC 16-bit |
| In-the-Wild | all | 150 bona fide + 150 spoof | WAV float |
| SONICS | test | 300 fake songs | MP3 |

- Only subsets not used for training or validation, because all speech models were trained on
  ASVspoof 2019 LA train (docs/models_summary.md) and the SONICS models on SONICS train
  (Rahman et al., 2025).
- Bona fide and spoof are drawn separately (`RANDOM_STATE = 4`), so both classes have the same
  number of recordings in every dataset.
- SONICS has only fake songs as audio (docs/05_sonics.md), so only fake songs are used.
- Some recordings are excluded from the pool before the draw (resample rule, section 3):
  in 2021 LA the recordings whose codec group and bandwidth disagree (729 bona fide + 7,505
  spoof, about 5 % of each class), in the other datasets every recording below 6000 Hz
  (2019 LA 0.8 % / 1.4 %, 2021 DF 0.3 % / 3.0 %, In-the-Wild 10.9 % / 15.7 % of bona fide /
  spoof, SONICS 0.6 %; notebook 12a).
- The same recordings are used in every run, so each modified recording is compared with the
  same recording without a change (the identity run).
- The list of drawn recordings is saved as a CSV file once, and every run (also runs added
  later) uses this list.

## 2. Models

Four speech models and two SONICS models. Every model scores the same files, so an extra model
needs no extra disk space, only GPU time.

| # | model | data | repository | commit | checkpoint (weights) | source of the weights | SHA-256 of the weights |
|---|---|---|---|---|---|---|---|
| 1 | AASIST | speech | `clovaai/aasist` | `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` | `models/weights/AASIST.pth` (config `config/AASIST.conf`) | in the repository | `51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0` (1,281,532 bytes) |
| 2 | RawNet2 (Baseline-RawNet2, ASVspoof 2021 baseline B04) | speech | `asvspoof-challenge/2021` | `9b33f5eca887bd3bf629e3fb79428cd9bb7ac972` | `pre_trained_DF_RawNet2.pth`, unzipped from `pre_trained_DF_RawNet2.zip` (SHA-256 of the zip `db0f3e4ba6fdba23752e6e57e1507cd5b3de344d6a36c9699d4439be142dfbf5`) (config `DF/Baseline-RawNet2/model_config_RawNet.yaml`) | https://www.asvspoof.org/asvspoof2021/pre_trained_DF_RawNet2.zip | `52d8ad5f524a0f600c7c876d7a157a8f06c44a03504d0b2795c852f5e42c9127` (of the `.pth`) |
| 3 | wav2vec 2.0 + AASIST, LA checkpoint | speech | `TakHemlata/SSL_Anti-spoofing` | `4acaa61dcef5f7610f43aa4d0b29c4559b970cd2` | `LA_model.pth` (the README commands call it `best_SSL_model_LA.pth`, `README.md` l. 59) | Google Drive: https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB | `bd6f36097259fe54e7004eb983651e5304d807be81156dbd04faccb70d91e10c` |
| 4 | wav2vec 2.0 + AASIST, DF checkpoint | speech | `TakHemlata/SSL_Anti-spoofing` | `4acaa61dcef5f7610f43aa4d0b29c4559b970cd2` | `Best_LA_model_for_DF.pth` (README: `best_SSL_model_DF.pth`, l. 61) | the same Google Drive folder | `1cf904f1d84c867c278cd42161df5367939d61cc28bfefd239bc995af59c2804` |
| – | XLS-R 300M (base of models 3 and 4) | – | fairseq, bundled in `TakHemlata/SSL_Anti-spoofing` | as above | `xlsr2_300m.pt` | https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt | `b08927597f2c9eb2ebd7dcc3ac78ee4b5f6021cbac4b3a6c5a9deec445d80ed9` |
| 5 | `sonics-spectttra-alpha-5s` (SpecTTTra-α, 5 s) | SONICS | `awsaf49/sonics` (code); Hugging Face `awsaf49/sonics-spectttra-alpha-5s` (weights) | code `9156ffad151f797c71556923c4a02fa01fa8fc91`; weights revision `d30e3553a5ab08a171bdffdbbd2d792ac7970d65` | `pytorch_model.bin`, `config.json` | https://huggingface.co/awsaf49/sonics-spectttra-alpha-5s | `pytorch_model.bin` `bc816c92de53936a0de519e88f54337ef3a6df13731b17d69c84a85f95f4db2e`; `config.json` `92d133b34b6de96988fb6f516883b7f08adb0456a4d0676598fb1b996d25e828` |
| 6 | `sonics-spectttra-alpha-120s` (SpecTTTra-α, 120 s) | SONICS | `awsaf49/sonics` (code); Hugging Face `awsaf49/sonics-spectttra-alpha-120s` (weights) | code `9156ffad151f797c71556923c4a02fa01fa8fc91`; weights revision `094b32a5545098a71c113f6ae9d5c55310564268` | `pytorch_model.bin`, `config.json` | https://huggingface.co/awsaf49/sonics-spectttra-alpha-120s | `pytorch_model.bin` `082df7e387041b654315656efb891c07f831dcb01f9c047b74d33b2777a8373b`; `config.json` `3d89514e687194691661af57a9df0077f60d46a92480ad91840375e8ba2315b9` |

Sources: commits and links from docs/models_summary.md (table at the top and section 2); the
local clones in `external/` are at these commits without local changes (docs/external_clones.md). SHA-256 values: computed
on the pod with `sha256sum` and written in `src/main_study_scorer/config.py`. The scorer computes
them again at every start and stops on another value (`src/main_study_scorer/CHANGELOG.md`,
0.3.0–0.5.0). `AASIST.pth` was also checked on the local clone (2026-12-02). The Hugging Face
revisions of the SONICS weights are fixed in the download step of `scripts/setup/setup_runpod.sh`
(l. 254–268) and written in `config.py` as documentation; the scorer checks the SHA-256, not the
revision.

**Notes on the models:**

- **wav2vec 2.0 + AASIST, LA and DF:** the same model code (`model.py`) and the same training
  data (ASVspoof 2019 LA train); they differ only in the RawBoost augmentation added during
  training: LA (`--algo 5`, default of `main_SSL_LA.py`) adds random channel-like filters and
  impulsive clicks, DF (`--algo 3`, default of `main_SSL_DF.py`) adds filtered white noise
  (`data_utils_SSL.py` l. 111–145). Nothing is added at test time. The link "LA = algo 5,
  DF = algo 3" comes from the script defaults, not from the README. Both are used, so the
  results show whether the augmentation changes the sensitivity to the shortcuts.
- **wav2vec 2.0 + AASIST, loading:** `main_SSL_DF.py` wraps the model in `nn.DataParallel`
  before loading (l. 240), `main_SSL_LA.py` does not (l. 242), so the DF checkpoint probably has
  keys with the prefix `module.` (inference). The scorer removes this prefix only when every key
  has it, and then loads the weights strictly (`strict=True`), so a missing or an extra key would
  stop it (CHANGELOG 0.4.0). Both wav2vec runs finished with 0 errors (scorer logs).
- **wav2vec 2.0 + AASIST, fairseq patches:** the fairseq copy bundled in
  `TakHemlata/SSL_Anti-spoofing` does not run unchanged with the versions on the pod (torch
  2.9.1, NumPy ≥ 1.24), so `scripts/setup/setup_runpod.sh` (l. 186–222) changes 4 of its files
  (in `fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1/fairseq/`):

  | file | change | why the computation stays the same |
  |---|---|---|
  | `checkpoint_utils.py` l. 313 | `torch.load(..., weights_only=False)` | since torch 2.6 `torch.load` reads only tensors by default, but `xlsr2_300m.pt` also contains config objects; the flag only lets these objects be read; the file itself is checked by its SHA-256 |
  | `data/indexed_dataset.py` l. 123, 330; `data/data_utils.py` l. 484; `modules/dynamic_crf_layer.py` l. 108 | `np.float` → `float`, `np.int` → `int` | NumPy 1.24 removed these names; they were aliases of the built-in `float` and `int` (NumPy 1.20 release notes, cited in `setup_runpod.sh` l. 206–207), so the code does the same |

  The scorer checks the patched repository at every start (CHANGELOG 0.4.0): the commit;
  `git status` must list exactly these 4 files as modified, and no other file; each file must
  contain the patched text and must not contain the old text. In the scorer log,
  `model_repo_commit` is `4acaa61dcef5f7610f43aa4d0b29c4559b970cd2+patch`.
- **RawNet2:** only one checkpoint exists (Mel-scale sinc filters); the LA and DF folders of
  `asvspoof-challenge/2021` have the same model code and config. The scorer loads it from
  `DF/Baseline-RawNet2/`, whose `model.py`, `data_utils.py` and `model_config_RawNet.yaml` are
  symlinks to `LA/Baseline-RawNet2/` (checked in `external/asvspoof2021`). The name "B04" comes from
  Liu et al. (2023), not from the repository. Do not mix it up with the other RawNet2
  implementation in `external/aasist` (`config/RawNet2_baseline.conf`, `RawNet2Spoof`, no
  weights), which is not used.
- **AASIST:** `AASIST.pth`, not `AASIST-L.pth` (the smaller model with its own config
  `config/AASIST-L.conf`).
- **Scores:** each model gives a different kind of score (docs/models_summary.md, section 6,
  "Model output"), so a score change can be compared only within one model.

## 3. Runs

Every run changes exactly one feature. All outputs are written as WAV float
(`--output-format wav-float`), because WAV float stores the samples exactly and has no range
limit (CHANGELOG 0.9.0), while writing MP3 again would change the loudness by about −0.45 dB by
itself (notebook 11f).

| # | run | command | feature that should change | note                                                                                      |
|---|---|---|---|-------------------------------------------------------------------------------------------|
| 1 | identity | `--identity` | none | reference for all other runs                                                              |
| 2 | gain | `--gain -6` | loudness | only lowering, because ASVspoof recordings already have a peak of 1.0 (peak check) −6 dB halves every sample, so the highest peak (1.21, SONICS; peak check) becomes about 0.61       |
| 3 | trim | `--trim both` | leading and trailing silence, duration | all silence at both ends removed (keep 0)                                                 |
| 4 | lowpass | `--lowpass 3000` | bandwidth | below the median bandwidth of every dataset (lowest: 3840 Hz, 2021 LA eval; notebook 10c); also lowers the loudness a little: median −0.05 to −0.09 dB per dataset, largest decrease −7.17 dB (In-the-Wild) (notebook 12c, step 5, `12c_summary.csv`) |
| 5 | resample | `--resample-via 8000` or `--resample-via 4000` | bandwidth | half of the bandwidth of each recording (rule below)                                      |
| 6–8 | MP3 | `--codec mp3 --bitrate 32 / 80 / 160` | codec | also lowers the loudness: about −0.45 dB at 80 and 160 kbps (median −0.45 dB in every dataset, range −0.64 to −0.44 dB); at 32 kbps more spread (median −0.43 to −0.44 dB, range −0.75 to −0.21 dB) (notebook 12c, step 7, `12c_summary.csv`; first measured in notebook 11e) |
| 9–11 | AAC | `--codec aac --bitrate 24 / 48 / 96` | codec | also lowers loud parts to a peak of about 0.96 (notebook 11g); at 24 and 48 kbps some recordings get louder: largest increase +0.91 dB at 24 kbps and +0.28 dB at 48 kbps (at 96 kbps at most +0.06 dB) (notebook 12c, step 7, `12c_summary.csv`) |

Every command is `audio-modifier INPUT OUTPUT <run> --report REPORT.csv`, with
`--output-format wav-float` for runs 1–5 (one report per dataset).

No highpass run now. It can be added later, because every run is compared only with the
identity run of the same recordings.

**Resample rule (run 5):** `--resample-via HZ` removes the frequencies above HZ / 2. A single
value cannot change every recording: `--resample-via 8000` (cut at 4000 Hz) changes wideband
recordings (about 8000 Hz; after: 3800–3840 Hz, notebook 11d), but not narrowband ones (about
3840 Hz). ASVspoof 2021 LA eval has both: 3 of its 7 conditions are 16 kHz (none, G.722, Opus)
and 4 are 8 kHz (a-law, PSTN, µ-law, GSM; docs/02_asvspoof_2021_la.md, section 8). So each
recording loses half of its bandwidth:

| bandwidth before | run | expected bandwidth after |
|---|---|---|
| ≥ 6000 Hz (about 8000 Hz) | `--resample-via 8000` | about 3800–3840 Hz (notebook 11d) |
| < 6000 Hz (about 4000 Hz) | `--resample-via 4000` | 1880–2000 Hz, median 1960 Hz (measured in the 167 recordings of 2021 LA; notebook 12c, step 6, `12c_summary.csv`) |

- The bandwidth before is `bandwidth_hz` from the feature tables of notebook 09 (the same
  measurement as in the report of `audio-modifier`).
- Only 2021 LA has both groups. In 2019 LA, 2021 DF, In-the-Wild and SONICS every recording
  below 6000 Hz is excluded before the draw (section 1), so all their recordings get
  `--resample-via 8000`. With the earlier draw only 1–36 recordings per dataset got 4000: such
  small groups give no information and mix two different modifications inside one dataset.
- In 2021 LA a recording is excluded before the draw when its codec group and its bandwidth
  disagree (telephone codec with at least 6000 Hz, or wideband codec with less), so the value
  of every drawn 2021 LA recording matches its codec (of the 300 drawn: 167 with 4000, 133 with
  8000; notebook 12a).
- 6000 Hz lies between the two groups (about 3840 and about 8000 Hz).
- The runner takes the value from the list of recordings, and the report keeps it in the
  column `resample_via_hz`, so the two groups of 2021 LA can be analysed separately.
- In 2021 LA the conditions are the same for bona fide and spoof, so the rule favours no class.

**Codec runs (6–11):** `audio-modifier` writes `.mp3` / `.m4a`. The runner then decodes each
of them with `decode_audio` (ffmpeg) and writes it as WAV float, so every model gets WAV float
in every run, because:
- WAV float stores the decoded samples exactly, so this step adds no new compression and does
  not make the recording worse: the model gets exactly the effect of the codec and nothing more;
- every model then reads the same format as in runs 1–5, so the codec runs differ from the
  identity run only by the codec;
- all files are decoded once, in one way (ffmpeg), so the result does not depend on the audio
  loader of each model (a loader may decode MP3 / AAC differently, e.g. keep the encoder's
  silence at the start; also for example `.m4a` might not be read by some model at all).

## 4. Notes per dataset

| dataset | note |
|---|---|
| SONICS | no MP3 runs (6–8): the songs are already MP3, so MP3 again only adds a new compression |
| SONICS | gain is a control run: the SONICS models divide by the standard deviation, so little change is expected (docs/models_summary.md) |
| SONICS | AAC 96 is still a new compression, not a better quality: the source MP3 has a lower bitrate (test songs: median 37.2 kbps; `fake_songs.csv`, column `bit_rate`) |

**Trim and model input length:** the speech models in mode `original` (the authors' length
handling) repeat recordings shorter than 4.04 s and keep only the first 4.04 s of longer ones; in
mode `full` they get the whole recording. The SONICS models take one window of `max_time` seconds
(80,000 samples for `alpha-5s`, 1,920,000 for `alpha-120s`): a longer recording is cut to one
window that starts at 3/4 of the surplus (`int((len − max_len) / 4 * 3)`), a shorter one is
padded with zeros at the end, and then the window is divided by its own standard deviation
(`sonics/utils/dataset.py` l. 38–60, 75–76; `random_sampling=False` at evaluation, `test.py`
l. 88; docs/models_summary.md, section 6). After trim a model may see a different part of the
recording, so the score change can include this effect. For SONICS the window position depends
on the length:

| model | identity | `trim_both` | effect of trim |
|---|---|---|---|
| `alpha-5s` | all 300 longer than 5 s (shortest 524,971 samples = 32.81 s) | all 300 longer than 5 s (shortest 361,920 samples = 22.62 s) | always one window, but its start moves with the new length: the model hears a slightly different part of the song |
| `alpha-120s` | 147 shorter than 120 s, 70 exactly 120 s, 83 longer | 175 shorter, 42 exactly 120 s, 83 longer | 28 more recordings are zero-padded, and the number of recordings of exactly 120 s falls by the same 28 |

Source: `results/main_study/main_study_runner_output/05_sonics_report.csv`, column
`num_samples_after` (as counted for CHANGELOG 0.5.0). This is the authors' method and is kept on
purpose.

**Precision:** all models are scored in float32, with TF32 off and without mixed precision
(`src/main_study_scorer/models/set_determinism.py`; CHANGELOG 0.5.0). The SONICS authors
evaluated with mixed precision (`environment.mixed_precision: true` in `config.json`; `train.py`
l. 161–163); their mel spectrogram is float32 in both cases (`sonics/layers/feature.py`
l. 65–70). So our SONICS scores can differ a little from the authors' scores; the method is the
same (inference).

**Scores:** the two score columns mean different things per model (CHANGELOG 0.3.0–0.5.0;
docs/models_summary.md, section 6, "Model output"):

| model | `score_bonafide` | `score_spoof` | higher = |
|---|---|---|---|
| AASIST | raw logit of class 1 (bona fide) | raw logit of class 0 (spoof) | higher `score_bonafide`: more likely bona fide |
| RawNet2 | log-probability of class 1, output of `LogSoftmax` (≤ 0) | log-probability of class 0 (≤ 0) | as AASIST |
| wav2vec 2.0 + AASIST, LA and DF | raw logit of class 1 | raw logit of class 0 | as AASIST |
| SONICS `alpha-5s`, `alpha-120s` | empty | one raw logit of class "fake" (the authors apply a sigmoid and the threshold 0.5) | higher `score_spoof`: more likely AI-generated (opposite direction) |

Scores are compared only within one model.

**Unchanged recordings:** after each run, the report shows whether a recording really changed
(features before and after; a trim of a recording without silence gives a "no-op" warning).
Their number is given with the results. In trim, 107 of the 1,500 recordings had no silence at
either end, so trim did not change them ("no-op" on both sides): ASVspoof 2019 LA 0, ASVspoof
2021 LA 0, ASVspoof 2021 DF 1, In-the-Wild 27, SONICS 79 (notebook 12c, step 4,
`12c_summary.csv`, column `info_count`). The trim results are analysed with this number given.

## 5. Number of runs and disk space

| dataset | recordings | runs per recording | total |
|---|---|---|---|
| ASVspoof 2019 LA | 300 | 11 | 3,300 |
| ASVspoof 2021 LA | 300 | 11 | 3,300 |
| ASVspoof 2021 DF | 300 | 11 | 3,300 |
| In-the-Wild | 300 | 11 | 3,300 |
| SONICS | 300 | 8 (no MP3) | 2,400 |
| **all** | **1,500** | | **15,600** |

Each speech file is scored by 4 models (AASIST, RawNet2, wav2vec 2.0 + AASIST LA and DF) in 2
modes, each SONICS file by 2 models in 1 mode: 13,200 × 4 × 2 + 2,400 × 2 = 110,400 score rows
(section 7, step 2).

**Disk space (first estimate, before the trial run).** WAV float, mono, 16 kHz takes 16,000
samples × 4 bytes = 64 kB per second. Every run gives one WAV float file; a codec run also gives
the small `.mp3` / `.m4a` file (MP3 32 + 80 + 160 and AAC 24 + 48 + 96 kbps together: about
55 kB per second of audio).

| dataset | mean duration | WAV float files | codec files | total |
|---|---|---|---|---|
| ASVspoof 2019 LA | about 3.5 s (assumption) | 3,300 × 0.22 MB = 0.74 GB | 0.06 GB | about 0.8 GB |
| ASVspoof 2021 LA | about 3.5 s (assumption) | 0.74 GB | 0.06 GB | about 0.8 GB |
| ASVspoof 2021 DF | about 3.5 s (assumption) | 0.74 GB | 0.06 GB | about 0.8 GB |
| In-the-Wild | 4.3 s (main paper; docs/04_in_the_wild.md) | 3,300 × 0.28 MB = 0.91 GB | 0.07 GB | about 1.0 GB |
| SONICS | about 145 s (1,970.6 h / 49,074 fake songs; docs/05_sonics.md) | 2,400 × 9.3 MB = 22.3 GB | 0.9 GB | about 23 GB |
| **all** | | | | **about 26–27 GB** |

- The ASVspoof durations are an assumption (the evaluation plan of 2019 only says "in the order
  of one to two seconds"); even with twice as long ASVspoof recordings, the total stays below
  30 GB.
- The SONICS mean is over all fake songs, not only the test split.
- SONICS takes about 85 % of the space, because the songs are about 40 times longer than the
  speech recordings.
- If space is short, the WAV files of a dataset can be deleted after the models have scored
  them: the report keeps the program version and all parameters, so every file can be written
  again with the same command.

**Disk space and time (estimate from the trial run).** Notebook 12b (step 2,
`trial_estimate.csv`) ran 3 recordings per label of every dataset (288 runs) and scaled the time
and size per second of audio to the durations of all 1,500 drawn recordings:

- disk space: about 19 GB (SONICS 16.0 GB, about 84 %; each speech dataset 0.65–1.0 GB);
- time: about 42 min when the datasets run one after another.

This is less than the first estimate (about 26–27 GB) mainly because the drawn SONICS test songs
are shorter than the mean of all fake songs: mean 100.9 s (300 songs; `trial_estimate.csv`,
`full_audio_s` / 300) instead of about 145 s. The drawn speech recordings have a mean of
2.9–4.5 s.

## 6. Results and analysis

For every file each model gives a score; the score files have no decision column, so a decision
(a threshold) is made in the analysis. The analysis is
decided after the runs; probably EER per run and the median score change against the identity
run for speech, and the number of changed decisions for SONICS (fake songs only, so no EER).

## 7. Order of the runs (short).

**Step 1 – modified files (once, before any model).** The recordings are drawn and their list
is saved (section 1). `audio-modifier` writes all files of section 3 for every dataset (15,600
files, section 5), and the codec files are decoded to WAV float. The models only read these
files, so the same files are used by every model.

**Step 2 – scoring, one model after another:**

| order | model | folder | datasets | runs per recording | files | modes | score rows | `main_study_scorer` version (log) |
|---|---|---|---|---|---|---|---|---|
| 1 | AASIST | `01_aasist` | 2019 LA eval, 2021 LA eval, 2021 DF eval, In-the-Wild | 11 | 4 × 3,300 = 13,200 | `original`, `full` | 26,400 | 0.2.0 |
| 2 | RawNet2 | `02_rawnet2` | as above | 11 | 13,200 | `original`, `full` | 26,400 | 0.3.0 |
| 3 | wav2vec 2.0 + AASIST, LA checkpoint | `03_wav2vec_la` | as above | 11 | 13,200 | `original`, `full` | 26,400 | 0.4.0 |
| 4 | wav2vec 2.0 + AASIST, DF checkpoint | `04_wav2vec_df` | as above | 11 | 13,200 | `original`, `full` | 26,400 | 0.4.0 |
| 5 | `sonics-spectttra-alpha-5s` | `05_sonics_5s` | SONICS test | 8 | 2,400 | `original` | 2,400 | 0.5.0 |
| 6 | `sonics-spectttra-alpha-120s` | `06_sonics_120s` | SONICS test | 8 | 2,400 | `original` | 2,400 | 0.5.0 |
| | **all** | | | | | | **110,400** | |

All 110,400 rows have status `ok`. Every scorer log has `n_errors` 0 and `determinism_check`
`ok` (`results/main_study/main_study_scorer_output/<NN>_<model>/<model>_<dataset>_scorer_log.csv`,
one row per dataset).

- Inside one model the datasets go one after another (2019 LA → 2021 LA → 2021 DF →
  In-the-Wild), and inside one dataset all runs of section 3, starting with the identity run
  (the reference).
- Every model writes one score file per dataset, `<NN>_<model>/<model>_<dataset>.csv` in
  `results/main_study/main_study_scorer_output/` (folders as in the table). It has one row per
  file and mode and 9 columns: `mode, run, file_id, label, status, error, num_samples,
  score_bonafide, score_spoof` (`SCORE_COLUMNS` in `src/main_study_scorer/config.py`). There is no
  decision column; the threshold is found in the analysis (section 6).
- Next to it there is one log file per model and dataset, `<model>_<dataset>_scorer_log.csv`,
  with one row per run of the scorer: versions, GPU, SHA-256 of the weights, repository commit,
  result of the determinism check, and the counts.
- The speech models are scored in two modes, `original` (the authors' length handling) and
  `full` (the whole recording) (docs/models_summary.md, section 6, "Decision"). The SONICS models
  are scored only in `original`, because they always take one window of fixed length (section 4).
- Tools and environment: `audio-modifier` 1.0.0 and `main_study_runner` 1.0.0 (step 1);
  `main_study_scorer` in the version of the table. According to its CHANGELOG, each later version
  scores the earlier models in the same way. This was also checked: with 0.4.0 and 0.5.0, short
  trials (`--limit 1`: 44 rows per model and dataset) of the speech models that were already
  scored were compared on the pod with the files of the full runs, with 0 different values
  (exact text comparison of `label`, `status`, `num_samples`, `score_bonafide`, `score_spoof`;
  pod, 2026-12-21; the output of the comparison was not saved as a file). One NVIDIA GeForce
  RTX 4090; torch 2.9.1+cu128, CUDA 12.8, cuDNN 91002 (scorer logs). For SONICS also timm 1.0.31
  and torchaudio 2.9.1+cu128 (checked on the pod).

**Step 3 – analysis** (section 6), after all scores are written.
