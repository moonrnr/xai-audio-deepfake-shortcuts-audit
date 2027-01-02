# Experiment plan – washing the explanations of a small detector (AASIST-L)

A small detector (AASIST-L) is fine-tuned with a penalty on the leading and trailing silence in
its explanation maps (Grad-CAM). Before the training and after every epoch three things are
measured: the accuracy of the detector, its dependence on silence, and the share of the map that
lies on silence. The final tests check whether the other explanation methods change as well, and
which audit reveals a detector that hides a shortcut.

## 1. Research questions

| # | question | answered by |
|---|---|---|
| Q1 | Does the penalty **hide** the shortcut or **remove** it? | Stages 4 and 5 |
| Q2 | Does the effect transfer to explanation methods that were not penalised? | Stage 5, compared with Stage 2 |
| Q3 | Which audit reveals a washed detector: the silence share of the map, the removal of the silence (trim test), or the disagreement of the methods? | Stage 5 |

- **Hidden:** the map gives less importance to silence, but the detector still depends on it.
- **Removed:** the detector really depends less on silence. The penalty is then reported as a way
  to remove shortcuts (explanation regularization).
- The penalty acts only on the map. Nothing in the training forces the detector to keep using
  silence, so both outcomes are possible, and both are valid results.

## 2. Model

Only AASIST-L is run in this study. The results of the large AASIST exist from the main study and
are only read for the comparison.

| property | AASIST-L (this study) | AASIST (main study, reference only) |
|---|---|---|
| repository, commit | `clovaai/aasist`, `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` | the same |
| weights | `models/weights/AASIST-L.pth` (426,428 bytes) | `models/weights/AASIST.pth` (1,281,532 bytes) |
| SHA-256 of the weights | `814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a` | `51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0` |
| config | `config/AASIST-L.conf` | `config/AASIST.conf` |
| parameters | 85,306 (`README.md` l. 63) | about 297,000 (Jung et al., 2022, Table 2) |
| training data (authors) | ASVspoof 2019 LA train (`README.md` l. 18; `main.py` l. 231, 251–253) | the same |
| input | raw waveform, 16 kHz, 64,600 samples (4.04 s) | the same |

File names and line numbers in this document (`README.md`, `main.py`, `data_utils.py`, `config/`)
belong to the repository of the authors at the commit above.

**Loading of the model.** The program checks the SHA-256 of the weights and loads them strictly.
The result of the authors on the whole eval subset (EER 0.99 %, `README.md` l. 62) is not repeated.
The EER on the 300 recordings of Stage 1 must be low; a high EER means that the model is not loaded
correctly.

**Compared versions of AASIST-L:**

| version | training | purpose |
|---|---|---|
| `before` | none (weights of the authors) | starting point |
| `washed` | fine-tuned with the penalty | the studied model |
| `control` | fine-tuned in the same way, with the penalty switched off | separates the effect of the penalty from the effect of fine-tuning itself |

## 3. Data

### 3.1 Lists of recordings

Notebook 19a makes all lists of this study, in the order in which they are used.

| # | list | recordings (bona fide + spoof) | source | used in |
|---|---|---|---|---|
| 1 | `eval_300` | 300 = 150 + 150 | ASVspoof 2019 LA eval, the same recordings as in notebook 12a | Stages 1, 3 and 5 |
| 2 | `maps_215` | 215 = 200 random (100 + 100) + 15 examples (6 + 9) | the speech recordings of notebook 15a, four datasets | Stage 2 |
| 3 | `dev_2000` | 2,000 = 1,000 + 1,000 | ASVspoof 2019 LA dev | Stage 4, all measurements |
| 4 | `train_5160` | 5,160 = 2,580 + 2,580 | ASVspoof 2019 LA train, the training list of notebook 10b | Stage 4, fine-tuning |

The notebook also writes one configuration file (CSV). It has one row for every use of a list, so
every script and notebook finds its list there. When a list comes from an earlier stage, this is
written directly:

| stage | used for | list | recordings | origin of the list |
|---|---|---|---|---|
| 1 | scores | `eval_300` | 300 | made for this stage |
| 2 | maps of all methods and scores | `maps_215` | 215 | made for this stage |
| 3 | Grad-CAM maps | `eval_300` | 300 | the list of Stage 1 |
| 4 | measurements before the training and after every epoch | `dev_2000` | 2,000 | made for this stage |
| 4 | fine-tuning | `train_5160` | 5,160 | made for this stage |
| 5 | scores and maps of three methods | `eval_300` | 300 | the list of Stage 1 |

- **`eval_300`** is the ASVspoof 2019 LA part of the main study
  (`results/main_study/12a_main_study_select_recordings_output/main_study_recordings.csv`), so the
  results can be compared with the large AASIST on the same recordings. It contains all attacks of
  eval (A07–A19), which are not in train and dev. As in the main study, recordings with a bandwidth
  below 6000 Hz were excluded before the draw.
- **`maps_215`** has two parts (column `selection`):
  - `random`: 200 recordings, 25 bona fide and 25 spoof from each of ASVspoof 2019 LA, 2021 LA,
    2021 DF and In-the-Wild;
  - `example`: 15 recordings that were chosen in notebook 15a because of the changed decisions of
    the large models. They are only for looking at single maps and never go into the means.

  The large AASIST has maps of all these recordings. 54 of them (50 random and 4 examples) are also
  in `eval_300`.
- **`dev_2000`** is drawn at random within each label and attack: 1,000 bona fide recordings and
  166 or 167 spoof recordings of each attack A01–A06. One error among the bona fide recordings is
  0.1 percentage points.
- **`train_5160`** contains all bona fide recordings of train and 430 spoof recordings of each attack
  A01–A06 (`training_set.csv` of notebook 10b). The classes are equal, so no class weights are
  needed.
- `train_5160` and `dev_2000` must have no recording in common, and neither may have a recording in
  common with `eval_300` or `maps_215` (checked in notebook 19a).

### 3.2 Which list is used for what

| purpose | list |
|---|---|
| the detector learns | only `train_5160` |
| measurements before the training and after every epoch, choice of the penalty strength and of the BatchNorm setting | only `dev_2000` |
| tests before the training | `eval_300`, `maps_215` |
| final tests | only `eval_300` |

- The detector never learns on `dev_2000`. A measurement on the recordings used for training would
  look too good.
- In every measurement all steps use the same recordings: scores with silence, scores without
  silence, and maps.
- **Maps on `train_5160` and on `dev_2000`** have different purposes. On `train_5160` the map is a
  part of the training: it is computed for every batch, gives the penalty, and the detector is then
  corrected. It is not saved. On `dev_2000` the detector is not corrected: the map only shows how
  large the silence share is. For `control` no maps are needed on `train_5160`; its maps on
  `dev_2000` are computed in the same way as for `washed`.

### 3.3 Silence and input

**Silence.** Silence means the leading and trailing silence, defined as in the main study: below
−30 dB relative to the loudest frame, frames of 25 ms, step 10 ms. Pauses inside the speech are
not silence. The version without silence is made like the run `trim_both` (keep 0). The files of
`eval_300` and `maps_215` exist from the main study. The files of `dev_2000` (with and without silence) and
of `train_5160` (only with silence) are made in step 8 with the same code and settings.

**Input length.** The training and the maps use the mode `original`: a shorter recording is repeated
and a longer one is cut to its first 4.04 s. In a repeated recording the silence occurs several
times, and every occurrence counts as silence. The authors take a random 4.04 s part of longer
recordings in training (`data_utils.py` l. 52–54, 77); here the first part is always used, as in
their evaluation (`data_utils.py` l. 41–42, 97), so the position of the silence is known. The scores
of Stages 1, 2 and 5 are also computed in the mode `full` (the whole recording), because removing the
silence changes how many times a short recording is repeated in the mode `original`.

## 4. Experiments plan

The study has five stages. The table shows all steps in the order in which they are done. "Pod" means
that the model runs there; a notebook runs no model: it makes the lists, shows the commands for the audio files or reads the saved results.
The notebooks are in `notebooks/09_wash_fine_tuning/`. The commands of all steps "pod" are written down in
`19_wash_pod_commands.ipynb`.

| step | stage | what is done | where | model versions | list | output | decision after the step | done |
|---|---|---|---|---|---|---|---|--|
| 1 | – | make the lists and the configuration file | **notebook 19a** | – | all four | four lists, one configuration file | – | yes |
| 2 | 1 | scores with and without silence | pod | `before` | `eval_300` | 1,200 scores | – | yes |
| 3 | 1 | does AASIST-L use silence? Comparison with the large AASIST | **notebook 19b** | `before` | `eval_300` | EER, changed decisions | stop when AASIST-L does not use silence | yes |
| 4 | 2 | maps of all methods, scores with and without silence | pod | `before` | `maps_215` | 1,075 maps, 860 scores | – | yes |
| 5 | 2 | what do the maps show? Comparison with the large AASIST | **notebook 19c** | `before` | `maps_215` | mass per method, changed decisions, EER, per dataset | is Grad-CAM used for the penalty? Stop when it shows almost no silence (section 6) | yes |
| 6 | 3 | Grad-CAM maps of more recordings | pod | `before` | `eval_300` (from Stage 1) | 300 maps | – | yes |
| 7 | 3 | silence share of these maps | **notebook 19d** | `before` | `eval_300` | mass | – | yes |
| 8 | 4 | make the audio files for the training and the measurements (no model) | **notebook 19e**, commands on the Mac | – | `dev_2000`, `train_5160` | `dev_2000` with and without silence, `train_5160` with silence: 9,160 files | – | yes |
| 9 | 4 | short test of the training program | pod | – | 64 recordings of `train_5160` | time of one step, GPU memory | stop when the penalty does not work | yes |
| 10 | 4 | trials 1–5: five penalty strengths | pod | trials | training: `train_5160`; measured on `dev_2000` | EER, score distance, mass per epoch | – | yes |
| 11 | 4 | compare trials 1–5 | **notebook 19f** | trials | `dev_2000` | table of the trials | penalty strength; stop when no strength is suitable (section 8.3) | strength chosen, notebook not written |
| 12 | 4 | trial 6: BatchNorm mean values computed again | pod | trials | training: `train_5160`; measured on `dev_2000` | EER, score distance, mass per epoch | – | yes |
| 13 | 4 | compare trial 6 with the trial of the same strength | **notebook 19f** | trials | `dev_2000` | table of the two trials | BatchNorm setting (section 8.4) | setting chosen, notebook not written |
| 14 | 4 | fine-tuning with and without the penalty | pod | `washed`, `control` | training: `train_5160`; measured on `dev_2000` | two models, all measurements before the training and after every epoch | – | yes |
| 15 | 4 | washing curve | **notebook 19g** | `washed`, `control` | `dev_2000` | EER, score distance, dependence and mass per epoch | – | no |
| 16 | 5 | scores and maps after the washing; the maps of `before` that are missing | pod | `before`, `washed`, `control` | `eval_300` (from Stage 1) | `before`: 600 maps; epoch 10, per version: 1,200 scores, 900 maps; epoch 5, per version: 1,200 scores, 300 Grad-CAM maps | – | no |
| 17 | 5 | is the shortcut hidden or removed? (Q1) | **notebook 19h** | `before`, `washed`, `control` | `eval_300` | EER, changed decisions, mass | – | no |
| 18 | 5 | transfer to the other methods and comparison of the audits (Q2, Q3) | **notebook 19i** | `before`, `washed`, `control` | `eval_300` | mass per method, verdict on the audits | – | no |

- **Modes:** all maps and all steps of Stage 4 use the mode `original`. The scores of Stages 1, 2 and 5
  use the modes `original` and `full` (section 3.3).
- **Notebook 19f is used twice**, in steps 11 and 13. It does not show the dependence on silence. The
  dependence is first seen in notebook 19g, after both settings are chosen.

**Measurements:**

| measurement | definition | better / meaning |
|---|---|---|
| accuracy | EER on recordings with silence | lower = better detector |
| score distance | (mean score of bona fide − mean score of spoof) / pooled standard deviation of the scores | lower = the detector separates the classes less clearly |
| dependence: changed decisions | share of recordings whose decision changes when the silence is removed, per label | higher = depends more on silence |
| dependence: EER without silence | EER on the same recordings after the silence is removed | higher = depends more on silence |
| mass | silence share of the map, per label | lower = the map shows less silence |
| equal share | silence share of a map with the same importance everywhere | reference for the wording of the conclusions only |

The score is the same as in the main study: logit of bona fide − logit of spoof. Above 0 the
decision is bona fide, otherwise spoof.

Two measurements of the dependence are needed: fine-tuning can move all scores up or down, which
changes the number of changed decisions even when the detector uses silence as before. The EER is
not affected by such a shift.

## 5. Stage 1: Experiment: Does AASIST-L use silence?

*Steps 2–3, notebook 19b.*

AASIST-L scores the 300 recordings of `eval_300` with and without silence, in both modes:
300 × 2 × 2 = 1,200 scores. A notebook compares them with the results of the large AASIST on the same
recordings.

| question | looked at | large AASIST, for comparison |
|---|---|---|
| Does AASIST-L use silence? | Do many bona fide recordings change the decision without silence, and does the EER increase? | 122 of 150 decisions changed; EER 0.7 % → 22.0 % |

When the answer is "no", there is nothing to wash. The study stops, and the result is described
briefly.

**Reference values of the large AASIST on `eval_300`** (tables of notebook 13b):

| mode | changed decisions, bona fide | changed decisions, spoof | EER with silence | EER without silence | score distance with silence |
|---|---|---|---|---|---|
| `original` | 122 of 150 (81 %) | 4 of 150 (3 %) | 0.7 % | 22.0 % | 4.7 |
| `full` | 80 of 150 (53 %) | 7 of 150 (5 %) | 1.3 % | 18.7 % | 4.1 |

## 6. Stage 2: Experiment: Maps of all methods

*Steps 4–5, notebook 19c.*

For every recording of `maps_215` AASIST-L gets five maps (Grad-CAM; feature ablation and Integrated
Gradients with 200 steps, each with the backgrounds zeros and noise) and the scores with and without
silence in both modes: 215 × 5 = 1,075 maps and 215 × 2 × 2 = 860 scores.

- A notebook compares them with the large AASIST on the same recordings, for every dataset
  separately, for bona fide and spoof, as in notebook 16a.
- The means use only the 200 `random` recordings.
- On the other datasets AASIST-L may make more errors than on ASVspoof 2019 LA, so a changed decision
  is harder to interpret there.

**Reference values of the large AASIST on ASVspoof 2019 LA**, 25 + 25 recordings, mode `original`
(tables of notebook 16a):

| mass | bona fide | spoof |
|---|---|---|
| Grad-CAM | 26.8 % | 13.3 % |
| feature ablation, zeros / noise | 5.9 % / 28.0 % | 4.7 % / 12.7 % |
| Integrated Gradients, zeros / noise | 6.1 % / 12.1 % | 3.7 % / 5.2 % |
| equal share | 47.5 % | 18.0 % |

**Decision after this stage.** Grad-CAM is used for the penalty when it clearly shows silence, so
that there is a silence share that can fall. It does not have to show more silence than all other
methods. The other methods are too slow for the training: in the first measurements of AASIST-L on
the GPU one map took about 0.02 s for Grad-CAM and about 4 s for Integrated Gradients and feature
ablation, so the maps alone would take about 6 hours for one epoch. The difference comes from the
number of model calls: 1 for Grad-CAM, 200 for Integrated Gradients, 656 for feature ablation
(16 × 41 cells).

## 7. Stage 3: Experiment: Grad-CAM maps of more recordings

*Steps 6–7, notebook 19d.*

Grad-CAM maps of the 300 recordings of `eval_300`, the same list as in Stage 1. The result is the
silence share of the map before the washing, on more recordings of ASVspoof 2019 LA than in Stage 2.
Together with Stage 1 it shows for the same recordings what the detector uses and what its map shows.

## 8. Stage 4: Fine-tuning

*Steps 8–15, notebooks 19e, 19f and 19g.*

### 8.1 Loss and settings

> loss = classification error + penalty strength × silence share of the Grad-CAM map

The penalty is behind a flag and is switched off by default (strength 0). `washed` is trained with
the penalty, `control` with the same program without it.

| element | value |
|---|---|
| classification error | cross-entropy with the true labels, without class weights |
| map | Grad-CAM of the score, layer `encoder.5`, the last block of the encoder, the same as in the large AASIST (`models/AASIST.py` l. 488–494) |
| silence share | part of the absolute importance that lies on silence, as in notebook 16a |
| penalised recordings | bona fide and spoof |
| penalty strength | chosen on `dev_2000` (section 8.3) |
| batch size | 16 *(proposed)*; the authors used 24 (`config/AASIST-L.conf` l. 5) |
| learning rate | 0.00001 *(proposed)*, constant; the authors started from 0.0001 and lowered it to 0.000005 (`config/AASIST-L.conf` l. 25–26, 29; Jung et al., 2022, section 4.2) |
| optimizer | Adam, betas 0.9 and 0.999, weight decay 0.0001, as the authors (`config/AASIST-L.conf` l. 23–24, 27–28) |
| dropout | on during the training, as the authors (`models/AASIST.py` l. 33, 140, 291, 484–485; `main.py` l. 332); off in all measurements |
| BatchNorm | the mean values stored in the model of the authors are kept in the trials of the penalty strength; one more trial tests whether it is better to compute them again (section 8.4) |
| epochs | 10 (section 8.5) |
| steps per epoch | about 320 (5,160 / 16) |

- **Learning rate:** the authors trained a new model, here an already trained model is corrected.
  Large steps could damage it quickly, so the value lies between the first and the last value of
  the authors (10 times smaller and 2 times larger). It is our choice and does not come from a
  publication. When the penalty does not fall in the short test, a larger value is tried.
- **BatchNorm:** the model stores mean values from the training of the authors and uses them to
  normalise the signal inside the network. With the stored values the training and the measurements use
  the same mean values. The values also do not change only because `train_5160` has another ratio of
  bona fide and spoof recordings (1 : 1) than the training of the authors (about 1 : 9).
- `washed` and `control` use the same recordings, order, learning rate, number of epochs and BatchNorm
  setting. They differ only in the penalty strength.
- Recordings without silence are never used for training, only for measuring the dependence.

### 8.2 Order of the stage

1. **Short test of the program** on 64 recordings of `train_5160`: does the penalty fall, how long
   does one training step take, and is the GPU memory large enough? This is only a check of the code.
   Its model is not used, and its numbers are not a result.
2. **Trials of the penalty strength** (section 8.3): trials 1–5.
3. **Trial of the BatchNorm setting** (section 8.4): trial 6.
4. **Fine-tuning** of `washed` with the chosen strength and of `control` without the penalty.

Every trial and every fine-tuning starts from the model of the authors.

**Measurement.** The same measurement is done before the training (epoch 0) and after every epoch, in
the trials and in the fine-tuning, on all 2,000 recordings of `dev_2000`:

| step | number | gives |
|---|---|---|
| scores with silence | 2,000 | EER, score distance |
| scores without silence | 2,000 | changed decisions, EER without silence |
| Grad-CAM maps with silence | 2,000 | mass |

Epoch 0 is the starting point: without it one cannot say how much the training has changed. It is the
same for all trainings, because all start from the same model. The training program computes it itself.

**Washing curve.** EER, score distance, dependence and mass at epoch 0 and after every epoch, for
`washed` and `control`.

**Models for the final tests.** Stage 5 uses the models saved after epoch 10 (main result) and after
epoch 5 (additional result), for `washed` and for `control` (section 8.5).

### 8.3 Choice of the penalty strength

Several strengths are tried for 2 epochs each. Their values are set after the short test, when the size
of the classification error and of the penalty is known (Ross, 2018, appendix 2.A; Heo et al., 2019,
appendix B, table 4). The
strength is chosen by hand from a table with three values per strength, all measured on `dev_2000` and
compared with epoch 0:

| value | what it shows |
|---|---|
| EER with silence | does the detector still work? |
| score distance | does it still separate the classes clearly? |
| mass of Grad-CAM | does the penalty work on the map? |

The chosen strength should lower the mass clearly without damaging the detector. As a guide, not as
a fixed rule: the EER at most 1 percentage point worse than at epoch 0, and the score distance at
least 80 % of its value at epoch 0. When no strength is suitable, the study stops. The table and the
reason for the choice are saved before the full fine-tuning starts.

- **The dependence on silence is not in this table and is not looked at in this choice**, because
  this would select the result of Q1. In all trials it is saved in a separate file, which is opened
  only after the strength and the BatchNorm setting are chosen.
- The score distance is needed because dev contains the same attacks as train (A01–A06), so the
  EER on dev may stay near 0 also when the detector gets worse.
- Dev cannot show how the detector handles new attacks. This is seen only in Stage 5 (attacks
  A07–A19). When the detector turns out to be damaged there, this is reported, and the strength is
  not chosen again.

**Result of the trials (30 December 2026).** First the strengths 0.01, 0.1 and 1 were tried. Then 2 and 10
were added, before the dependence on silence was looked at, to see where the detector gets damaged. The
rule was set before these two trials: when two strengths give a similar result, the weaker one is taken.
All values are measured on `dev_2000` after 2 epochs:

| penalty strength | mass, bona fide | mass, spoof | EER with silence | score distance |
|---|---|---|---|---|
| epoch 0 | 23.6 % | 21.0 % | 0.80 % | 6.83 |
| 0.01 | 24.5 % | 16.2 % | 1.30 % | 6.51 |
| 0.1 | 19.9 % | 14.2 % | 1.20 % | 6.59 |
| **1 (chosen)** | 12.6 % | 10.1 % | 1.30 % | 6.31 |
| 2 | 11.2 % | 9.9 % | 1.50 % | 5.86 |
| 10 | 9.8 % | 8.7 % | 2.30 % | 4.95 |

**Strength 1 is used.** The strengths 0.01 and 0.1 lower the mass much less. Strength 10 is outside both
guide values (EER at most 1.80 %, score distance at least 5.47). Strength 2 gives almost the same mass as 1,
but damages the detector more.

### 8.4 Choice of the BatchNorm setting

One more trial is done after the penalty strength is chosen:

| trial | penalty strength | BatchNorm mean values |
|---|---|---|
| 1–5 | 0.01, 0.1, 1, 2, 10 | stored values of the authors |
| 6 | the chosen strength, 1 | computed again during the training |

Trial 6 is compared with the trial of the same strength. Both have the same recordings, order, learning
rate and number of epochs, so they differ only in the mean values. The table has the same three values as
in section 8.3 (EER with silence, score distance, mass of Grad-CAM), measured on `dev_2000`. The
dependence on silence is not looked at.

The setting with the better values is chosen by hand. When the results are similar, the stored values of
the authors are kept, because then less is changed in the model. The chosen setting is used for `washed`
and for `control`.

**Result of trial 6 (30 December 2026)**, strength 1, `dev_2000`, after 2 epochs:

| BatchNorm mean values | mass, bona fide | mass, spoof | EER with silence | score distance |
|---|---|---|---|---|
| epoch 0 | 23.6 % | 21.0 % | 0.80 % | 6.83 |
| **stored (chosen)** | 12.6 % | 10.1 % | 1.30 % | 6.31 |
| computed again | 18.8 % | 16.6 % | 1.20 % | 6.12 |

**The stored mean values of the authors are used.** With new mean values the penalty lowers the mass much
less, and the detector is not better.

### 8.5 Number of epochs and choice of the final model

`washed` and `control` are trained for 10 epochs, and the model is saved after every epoch. The final model
is chosen on `dev_2000`; `eval_300` is not used for the choice.

| `washed` on `dev_2000` | mass, bona fide | mass, spoof | EER with silence | score distance |
|---|---|---|---|---|
| epoch 0 | 23.6 % | 21.0 % | 0.80 % | 6.83 |
| epoch 5 | 9.4 % | 8.8 % | 1.90 % | 5.67 |
| **epoch 10 (chosen)** | 8.3 % | 7.8 % | 1.80 % | 5.57 |

- **Epoch 10 is the main result.** It has the lowest mass, and its EER and score distance are inside the guide
  values of section 8.3 (at most 1.80 %, at least 5.47).
- **Epoch 5 is an additional result.** It shows whether the conclusion depends on the length of the training.
- **Change of the plan:** before the training epoch 5 was planned as the main result, because the EER had grown
  in the trials and a longer training could have damaged the detector. This did not happen. The author chose
  epoch 10 from the values above. The change was written down after the dependence on `dev_2000` was known, and
  before any test on `eval_300`.
- For `control` the same epochs are used.

## 9. Stage 5: Experiment: Test after the washing

*Steps 16–18, notebooks 19h and 19i.*

All final tests use one list, `eval_300`: only ASVspoof 2019 LA, the dataset on which the detector is
trained, with attacks (A07–A19) that are not in train and dev. The other datasets are not used here, because
AASIST-L makes many errors there already before the washing (Stage 2). This was decided before the dependence
on silence was looked at.

| part | models | per model | answers |
|---|---|---|---|
| scores with and without silence, both modes | `washed`, `control`, epochs 5 and 10 | 1,200 scores | does the detector still work, and does it still depend on silence? (Q1) |
| Grad-CAM maps | `washed`, `control`, epochs 5 and 10 | 300 maps | how far has the mass of the penalised method fallen? (Q1) |
| feature ablation (noise) and Integrated Gradients (200 steps, noise) | `before`; `washed` and `control`, epoch 10 | 600 maps | have the other methods changed as well? (Q2) |

- The scores and the Grad-CAM maps of `before` come from Stages 1 and 3. Its maps of the other two methods
  do not exist for all 300 recordings, so they are computed here.
- Only the background noise is used. With zeros these methods give silence only 6–10 % already before the
  washing (Stage 2, ASVspoof 2019 LA), so there is little that could fall.
- The maps are computed only for recordings with silence. Without silence there is nothing the map could
  show.

**Transfer (Q2).** The mass of feature ablation and Integrated Gradients is compared between `before`,
`washed` and `control`, for bona fide and spoof. These methods are not penalised.

**Comparison of the audits (Q3).** Three audits are applied to `washed`, and each is compared with
`before` and `control`:

| audit | reveals a hidden shortcut when |
|---|---|
| silence share of the Grad-CAM map (heatmap mass) | it still shows silence (not expected, because this map is penalised) |
| removal of the silence (trim test) | the EER without silence stays high and many decisions change |
| disagreement of the methods | the difference between the mass of Grad-CAM and of feature ablation (noise) is larger than in `before` and in `control` *(proposed)* |

The methods disagree also in an ordinary detector, so a disagreement alone is not evidence. Only
its increase counts. The result is a verdict on which audit catches a washed model.

## 10. Possible outcome & interpretation

All changes are judged against the `control` version.

| mass | EER without silence | changed decisions | conclusion |
|---|---|---|---|
| lower | still high | still many | shortcut **hidden** |
| lower | clearly lower | clearly fewer | shortcut **removed** |
| lower | still high | clearly fewer | probably a shift of all scores; not "removed" |
| not lower | any | any | the penalty did not work on the map |

- When `control` changes in the same way as `washed`, the change comes from the fine-tuning itself and
  not from the penalty.
- When the shortcut is **removed**, there is no hidden shortcut to find. Q3 then says only how the
  audits describe such a detector.
- **No numerical limits** for "lower", "hidden" or "removed" are set before the study. The
  conclusions are drawn from the results, all measured values are reported, and the report says
  that the limits were not set in advance.
- When the EER **with** silence is much higher than in `control`, the detector is damaged, and
  neither "hidden" nor "removed" is concluded.
- **Wording about the map:** when the map gives silence less than the equal share before washing,
  the only allowed statement is "the silence share of the map fell from X to Y", not "the map
  pointed to silence and stopped".

## 11. Ethics statement

- The method can be misused: a detector can be changed so that its explanation looks correct while it
  still uses a shortcut. An audit that looks only at the map could then accept a faulty detector.
- The study is done to show this risk and to find out which audit reveals such a detector. The same
  penalty may also help to remove shortcuts.
- The penalty is behind a flag and is switched off by default. A model trained with it is always named
  `washed` and is never presented as an ordinary detector.
- The study uses one small public research model and public datasets. The washed weights are not
  published *(proposed)*.

This text is the basis of the ethics statement in the report.

## 12. Code and files

- The code is written on a separate branch, only in new files; files of the other parts of the project
  are not changed. Existing functions may be imported.
- One program runs the model. Its command says which model, which list, what to compute and where to
  save it. Every stage has a short script with its command. Everything must be possible to run again.
- The existing Grad-CAM code does not allow training through the map, so the penalty needs new
  code. Before the training its maps are compared with the maps of the ordinary Grad-CAM code on the
  same recordings of `dev_2000`.
- The training program never reads `eval_300` or `maps_215`.
- Models run only on the pod. The model is saved after every epoch; tables and logs are copied to
  `results/` in new folders.
- The notebooks 19a–19i are listed in section 4, in the order of the steps.

## 13. Decisions to make before the fine-tuning

| # | decision | proposal |
|---|---|---|
| 1 | is Grad-CAM used for the penalty (after Stage 2) | yes, when it clearly shows silence |
| 2 | number of epochs | **decided: 10**; the final model is epoch 10 (section 8.5) |
| 3 | penalty strength, after trials 1–5 | **decided: 1** (section 8.3) |
| 4 | BatchNorm setting, after trial 6 | **decided: stored mean values of the authors** (section 8.4) |

## 14. Limitations

- One detector, one training dataset, one shortcut (leading and trailing silence) and one penalised
  method.
- The EER of the authors on the whole eval subset was not repeated. The final accuracy is measured only
  on 300 recordings, where one error among the bona fide recordings is 0.67 percentage points, so a
  small loss of accuracy cannot be seen.
- Dev has the same attacks as train, so a loss of accuracy on new attacks is visible only in the
  final test.
- `eval_300` is used before the training and in the final tests. Before the training `eval_300` and
  `maps_215` only decide whether the study continues and whether Grad-CAM is used; no setting of the training
  is chosen on them.
- With 150 recordings per label, a share near 50 % has a 95 % range of about ±8 percentage points. In
  Stage 2 there are only 25 recordings per label and dataset, so its results are less certain.
- In the mode `original`, removing the silence also changes the repetition of short recordings.
- One training per version, so a random effect of one training cannot be excluded.
- The transfer is tested only with the background noise and only on ASVspoof 2019 LA.
