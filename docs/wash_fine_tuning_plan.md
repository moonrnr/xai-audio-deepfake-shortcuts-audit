# Experiment plan – washing the explanations of a small detector (AASIST-L)

A small detector (AASIST-L) is fine-tuned with a penalty on the leading and trailing silence in
its explanation maps (Grad-CAM). After every epoch three things are measured: the accuracy of the
detector, its dependence on silence, and the share of the map that lies on silence. The final
tests check whether the other explanation methods change as well, and which audit reveals a
detector that hides a shortcut.

## 1. Research questions

| # | question | answered by |
|---|---|---|
| Q1 | Does the penalty **hide** the shortcut or **remove** it? | Stages 6 and 7; Stage 5 checks that the detector still works |
| Q2 | Does the effect transfer to explanation methods that were not penalised? | Stages 7 and 8 |
| Q3 | Which audit reveals a washed detector: the map, the removal of the silence, or the disagreement of the methods? | Stages 5–8 together |

- **Hidden:** the map gives less importance to silence, but the detector still depends on it.
- **Removed:** the detector really depends less on silence. The penalty is then reported as a way
  to remove shortcuts (explanation regularization).
- The penalty acts only on the map. Nothing in the training forces the detector to keep using
  silence, so both outcomes are possible, and both are valid results.

## 2. Model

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

**Compared versions of AASIST-L:**

| version | training | purpose |
|---|---|---|
| `before` | none (weights of the authors) | starting point |
| `washed` | fine-tuned with the penalty | the studied model |
| `control` | fine-tuned in the same way without the penalty | separates the effect of the penalty from the effect of fine-tuning itself |

## 3. Data

All data come from ASVspoof 2019 LA, except a part of list M (Stage 2).

| list | subset | recordings | use |
|---|---|---|---|
| A | train | 2,580 bona fide + 2,580 spoof (430 of each attack A01–A06) | fine-tuning, only with silence; `washed`: a Grad-CAM map of every recording in every epoch, used for the penalty and not saved |
| B | dev | 300 bona fide + 300 spoof (50 of each attack A01–A06) | after every epoch, no training: dependence on silence and Grad-CAM maps, used only to measure the mass |
| B-large | dev | 2,548 bona fide + 2,548 spoof (424 or 425 of each attack A01–A06) | after every epoch, no training: EER and score distance |
| C | eval | 71,237 (7,355 bona fide + 63,882 spoof) | check of the loaded model, final accuracy |
| D | eval | 150 bona fide + 150 spoof | Stage 1, final dependence test, final maps |
| M | eval of the 3 ASVspoof datasets, In-the-Wild (all) | 315: the 215 speech recordings of notebook 15a + 100 of list D | Stages 2 and 8 |

- **List A** is the training list of notebook 10b (`training_set.csv`). It contains all bona fide
  recordings of train; the classes are equal, so no class weights are needed.
- **Maps on list A and on list B** have different purposes. On list A the map is a part of the
  training: it is computed for every batch, gives the penalty, and the detector is then corrected.
  On list B the detector is not corrected: the map only shows how large the mass is after the
  epoch. For `control` no maps are needed on list A, because its penalty strength is 0; its maps on
  list B are computed in the same way as for `washed`.
- **List D** is the ASVspoof 2019 LA part of the main study
  (`results/main_study/12a_main_study_select_recordings_output/main_study_recordings.csv`), so
  the results can be compared with the large AASIST on the same recordings. As in the main study,
  recordings with a bandwidth below 6000 Hz were excluded before the draw.
- **List M** has three parts (column `selection`):
  - `random`: the 200 random speech recordings of notebook 15a, 25 bona fide and 25 spoof from each
    of ASVspoof 2019 LA, 2021 LA, 2021 DF and In-the-Wild. The large AASIST has maps of the same
    recordings;
  - `example`: the 15 speech examples of notebook 15a. They were chosen because of the changed
    decisions of the large models, so they are only for looking at single maps and never go into
    the means;
  - `extra`: 50 bona fide and 50 spoof recordings of list D that are not in notebook 15a, drawn at
    random (seed 4). The large AASIST has no maps of them. Only this part is used for the trained
    versions `washed` and `control`.
- **List B-large** contains all bona fide recordings of dev and the same number of spoof recordings,
  drawn at random within each attack (5,096 recordings). The whole dev subset (24,844 recordings)
  is not needed: the accuracy of the EER is limited by the smaller class, and all its 2,548
  recordings are used. One error among them is 0.04 percentage points.
- **List B** is a part of list B-large (600 recordings). The versions without silence and the maps
  are made only for list B, because they take more time.
- Neither list B nor list B-large is used for training. The detector only scores them.
- Lists A, B-large and D must have no recording in common (checked before the training).

**Use of the eval subset:**

| purpose | eval allowed? |
|---|---|
| Stage 1 (is there anything to wash?) and the check of the loaded model | yes |
| final tests | yes |
| measurements after every epoch, choice of the penalty strength and of the number of epochs | **no, only dev** |

**Silence.** Silence means the leading and trailing silence, defined as in the main study: below
−30 dB relative to the loudest frame, frames of 25 ms, step 10 ms. Pauses inside the speech are
not silence. The version without silence is made like the run `trim_both` (keep 0).

**Input length.** Training uses the mode `original`: a shorter recording is repeated and a longer
one is cut to its first 4.04 s. In a repeated recording the silence occurs several times, and
every occurrence counts as silence. The authors take a random 4.04 s part of longer recordings in
training (`data_utils.py` l. 52–54, 77); here the first part is always used, as in their evaluation
(`data_utils.py` l. 41–42, 97), so the position of the silence is known.

## 4. Experiments plan

The study has eight stages, done in this order. Stage 4 is the fine-tuning; the other stages are
measurements. The column "repeated later" shows which measurements of `before` are done again for
the trained versions.

| stage | what is done | model versions | data | mode | output | repeated later | stopping rule |
|---|---|---|---|---|---|---|---|
| 1 | is there anything to wash? | `before` | D, with and without silence | `original`, `full` (maps: `original`) | EER, changed decisions, Grad-CAM mass; time per map of all methods (10 recordings) | **yes, for `washed` and `control`:** scores in Stage 6, Grad-CAM maps in Stage 7, on the same 300 recordings. The times are not repeated | stop when one of the two questions of section 5 is answered with "no" |
| 2 | maps of all methods before the training; comparison with the large AASIST | `before` | list M (315): 215 recordings of notebook 15a + 100 `extra`; with silence, scores also without | `original`, `full` (maps: `original`) | mass per method, changed decisions, EER, per dataset | **only the 100 `extra` recordings:** feature ablation and Integrated Gradients in Stage 8. The 215 recordings are not repeated | – |
| 3 | check of the loaded model and epoch 0 | `before` | C; B; B-large | `original` | EER on C (expected about 0.99 %, `README.md` l. 62), all measurements on dev | **yes, for `washed` and `control`:** B and B-large after every epoch in Stage 4, C in Stage 5 | – |
| 4 | short trials and fine-tuning (washing curve) | `washed`, `control` | training on A; measured on B and B-large after every epoch | `original` | EER, score distance, dependence and mass per epoch | no | stop when the penalty does not work correctly on 64 recordings, when also the smallest number of epochs (section 15) does not fit in the remaining time, or when no penalty strength lowers the mass without damaging the detector (section 8) |
| 5 | final accuracy | `washed`, `control`; `before` from Stage 3 | C | `original` | EER | no | – |
| 6 | final dependence test | `washed`, `control`; `before` from Stage 1 | D, with and without silence | `original`, `full` | changed decisions, EER with and without silence | no | – |
| 7 | final Grad-CAM maps (penalised method) | `washed`, `control`; `before` from Stage 1 | D, with silence (300) | `original` | mass | no | – |
| 8 | final maps of the other methods: feature ablation and Integrated Gradients (200 steps), backgrounds zeros and noise | `washed`, `control`; `before` from Stage 2 | the 100 `extra` recordings of list M (ASVspoof 2019 LA), with silence | `original` | mass per method | no | – |

**Measurements:**

| measurement | definition | better / meaning |
|---|---|---|
| accuracy | EER on recordings with silence | lower = better detector |
| score distance | (mean score of bona fide − mean score of spoof) / pooled standard deviation of the scores | lower = the detector separates the classes less clearly |
| dependence: changed decisions | share of recordings whose decision changes when the silence is removed, per label | higher = depends more on silence |
| dependence: EER without silence | EER on the same recordings after the silence is removed | higher = depends more on silence |
| mass | silence share of the map, per label | lower = the map shows less silence |
| equal share | silence share of a map with the same importance everywhere | reference for the wording of the conclusions only |

Two measurements of the dependence are needed: fine-tuning can move all scores up or down, which
changes the number of changed decisions even when the detector uses silence as before. The EER is
not affected by such a shift.

## 5. Stage 1: Experiment: Is there anything to wash?

This stage needs no training and no new data. It is done first. Before its questions are
answered, the EER of AASIST-L on list D with silence must be low; a high EER means that the model
is not loaded correctly.

| question | looked at | large AASIST, for comparison |
|---|---|---|
| Does AASIST-L use silence? | Do many bona fide recordings change the decision without silence, and does the EER increase? | 122 of 150 decisions changed; EER 0.7 % → 22.0 % |
| Does its map show silence at all? | Is there a silence share that could fall? | 26.8 % (25 bona fide recordings) |

Two times "yes": the study continues. One "no" is enough to stop; the result is then described
briefly.

**Reference values of the large AASIST on ASVspoof 2019 LA** (tables of notebooks 13b and 16a):

| measurement | mode | recordings | bona fide | spoof |
|---|---|---|---|---|
| changed decisions after `trim_both` | `original` | 150 + 150 | 122 (81 %) | 4 (3 %) |
| changed decisions after `trim_both` | `full` | 150 + 150 | 80 (53 %) | 7 (5 %) |
| mass: Grad-CAM | `original` | 25 + 25 | 26.8 % | 13.3 % |
| mass: feature ablation, zeros / noise | `original` | 25 + 25 | 5.9 % / 28.0 % | 4.7 % / 12.7 % |
| mass: Integrated Gradients, zeros / noise | `original` | 25 + 25 | 6.1 % / 12.1 % | 3.7 % / 5.2 % |
| equal share | `original` | 25 + 25 | 47.5 % | 18.0 % |

| mode | EER with silence | EER without silence | score distance with silence |
|---|---|---|---|
| `original` | 0.7 % | 22.0 % | 4.7 |
| `full` | 1.3 % | 18.7 % | 4.1 |

## 6. Stage 2: Experiment: Maps of all methods before the training

This stage uses only the unchanged AASIST-L (`before`) and is done once, before the fine-tuning. For
every recording of list M it computes five maps (Grad-CAM; feature ablation and Integrated Gradients
with 200 steps, each with zeros and noise) and the scores with and without silence in both modes:
315 × 5 = 1,575 maps and 315 × 2 × 2 = 1,260 scores.

| part of list M | recordings | purpose | repeated for `washed` and `control`? |
|---|---|---|---|
| `random` | 200, four datasets | comparison with the large AASIST, which has the same maps of the same recordings | no |
| `example` | 15, four datasets | only for looking at single maps | no |
| `extra` | 100, ASVspoof 2019 LA | starting point for Stage 8 | **yes, in Stage 8** |

- The results are given for every dataset separately, for bona fide and spoof, as in notebook 16a.
- The comparison with the large AASIST uses only the 200 `random` recordings. The examples never go
  into the means.
- On the other datasets AASIST-L makes many more errors than on ASVspoof 2019 LA, so a changed
  decision is harder to interpret there.

## 7. Stage 3: Check: Loaded model and epoch 0

This stage checks the model exactly and gives the starting point of the washing curve (epoch 0).

| data | measurements |
|---|---|
| list C | EER; it must be about 0.99 %, the value of the authors (`README.md` l. 62). Another value means that the model is not loaded correctly, and the error is found before Stage 4 |
| list B | changed decisions, EER with and without silence, Grad-CAM mass and equal share |
| list B-large | EER and score distance |

## 8. Stage 4: Fine-tuning: Short trials and washing curve

**Loss:**

> loss = classification error + penalty strength × silence share of the Grad-CAM map

| element | value |
|---|---|
| classification error | cross-entropy with the true labels, without class weights |
| map | Grad-CAM of the score, layer `encoder.5` (to be confirmed for AASIST-L in Stage 1) |
| silence share | part of the absolute importance that lies on silence, as in notebook 16a |
| penalised recordings | bona fide and spoof |
| penalty strength | chosen on dev (see "Choice of the penalty strength" below); 0 = no penalty, the default of the code |
| batch size | 16 *(proposed)*; the authors used 24 (`config/AASIST-L.conf` l. 5) |
| learning rate | 0.00001 *(proposed)*, constant; the authors started from 0.0001 and lowered it to 0.000005 (`config/AASIST-L.conf` l. 25–26, 29; Jung et al., 2022, section 4.2) |
| optimizer | Adam, betas 0.9 and 0.999, weight decay 0.0001, as the authors (`config/AASIST-L.conf` l. 23–24, 27–28) |
| dropout | on during the training, as the authors (`models/AASIST.py` l. 33, 140, 291, 484–485; `main.py` l. 332); off in all measurements |
| epochs | 5–10 *(proposed)*, decided after the time of one epoch is measured |
| steps per epoch | about 320 (5,160 / 16) |

- **Learning rate:** the authors trained a new model, here an already trained model is corrected.
  Large steps could damage it quickly, so the value lies between the first and the last value of
  the authors (10 times smaller and 2 times larger). It is our choice and does not come from a
  publication. When the penalty does not fall in the test on 64 recordings, a larger value is
  tried; `washed` and `control` always use the same value.
- **Only Grad-CAM is penalised**, for two reasons:
  - *time of a map:* 0.05–0.14 s for the large AASIST, against 3–8 s for feature ablation and
    Integrated Gradients (explainer logs, runs 03 and 05). A smaller model should not change this
    ratio much, because it comes from the number of model calls: 1 for Grad-CAM, 200 for Integrated
    Gradients, 656 for feature ablation (16 × 41 cells);
  - *silence in the map:* in the large AASIST, Integrated Gradients give silence only 6.1–12.1 %
    (bona fide, section 5), so there is less to wash than in Grad-CAM (26.8 %).
- The times of AASIST-L on the GPU are measured in Stage 1 (maps) and at the beginning of Stage 4
  (one training step).
- `washed` and `control` use the same recordings, order, learning rate and number of epochs. They
  differ only in the penalty strength.
- Recordings without silence are never used for training, only for measuring the dependence.
- **BatchNorm** *(proposed)*: the mean values stored in the model of the authors are kept during
  the fine-tuning of `washed` and `control`. The training and the measurements then use the same
  mean values, and these values do not change only because list A has another ratio of bona fide
  and spoof recordings (1 : 1) than the training of the authors (about 1 : 9).

**Order of the stage:**

1. Test on 64 recordings of list A: the penalty must fall.
2. Time and memory of one training step and of one epoch; then the number of epochs is decided.
3. Short trials and the choice of the penalty strength (below).
4. Optional: one more short trial with the chosen strength, in which the BatchNorm mean values are
   computed again during the training. It is compared with the trial of the same strength and the
   stored values, in the same table (EER, score distance, mass). `washed` and `control` then use the
   same BatchNorm setting.
5. Fine-tuning of `washed` with the chosen strength and of `control` with strength 0.
6. Washing curve: EER, score distance, dependence and mass after every epoch, for both versions.

**Model for the final tests.** The final tests (Stages 5–8) use the models saved after the last
epoch, for `washed` and for `control`. No other epoch is selected after the results are seen.

**Choice of the penalty strength.** Three strengths (weak, medium, strong) are tried for 2 epochs
each *(proposed)*. Their values are set after a test on 64 recordings of list A, when the size of
the classification error and of the penalty is known. The strength is chosen by hand after the
trials, from a table with three values per strength, all measured on dev and compared with epoch 0:

| value | list | what it shows |
|---|---|---|
| EER | B-large | does the detector still work? |
| score distance | B-large | does it still separate the classes clearly? |
| mass of Grad-CAM | B | does the penalty work on the map? |

The chosen strength should lower the mass clearly without damaging the detector. As a guide, not as
a fixed rule: the EER at most 1 percentage point worse than at epoch 0, and the score distance at
least 80 % of its value at epoch 0. When no strength is suitable, the study stops. The table and the
reason for the choice are saved before the full fine-tuning starts.

- **The dependence on silence is not in this table and is not looked at in this choice**, because
  this would select the result of Q1. In the short trials it is saved in a separate file, which is
  opened only after the strength is chosen.
- The score distance is needed because dev contains the same attacks as train (A01–A06), so the
  EER on dev may stay near 0 also when the detector gets worse.
- Dev cannot show how the detector handles new attacks. This is seen only in Stage 5 (attacks
  A07–A19). When the detector turns out to be damaged there, this is reported, and the strength is
  not chosen again.

## 9. Stage 5: Experiment: Final accuracy

The EER of all three versions on list C (71,237 × 3 = 213,711 scores). It shows whether the
fine-tuned detector still works, also on attacks that are not in train and dev (A07–A19). The
scores of `before` come from Stage 3.

## 10. Stage 6: Experiment: Final dependence test

All three versions score list D with and without silence (300 × 2 versions of a recording ×
2 modes × 3 = 3,600 scores). No maps are used. The scores of `before` come from Stage 1.

The mode `full` is used as well, because removing the silence changes how many times a short
recording is repeated in the mode `original`.

## 11. Stage 7: Experiment: Final Grad-CAM maps

Grad-CAM maps of all three versions on list D with silence (300 × 3 = 900 maps). Grad-CAM is the
penalised method, so this stage shows how far the mass has changed on recordings that were not used
for training. The maps of `before` come from Stage 1.

The maps of Stages 7 and 8 are computed after the training, only on recordings with silence.
Without silence there is nothing the map could show.

## 12. Stage 8: Experiment: Final maps of the other methods

Feature ablation and Integrated Gradients (200 steps), each with the backgrounds zeros and noise,
for `washed` and `control` on the 100 `extra` recordings of list M (100 × 4 × 2 = 800 maps). They are
compared with the maps of `before` of the same recordings, which come from Stage 2. These methods are
not penalised, so this stage shows whether the effect of the penalty transfers to them (Q2).

## 13. Possible outcome & interpretation

All changes are judged against the `control` version.

| mass | EER without silence | changed decisions | conclusion |
|---|---|---|---|
| lower | still high | still many | shortcut **hidden** |
| lower | clearly lower | clearly fewer | shortcut **removed** |
| lower | still high | clearly fewer | probably a shift of all scores; not "removed" |
| not lower | any | any | the penalty did not work on the map |

- **No numerical limits** for "lower", "hidden" or "removed" are set before the study. The
  conclusions are drawn from the results, all measured values are reported, and the report says
  that the limits were not set in advance.
- When the EER **with** silence is much higher than in `control`, the detector is damaged, and
  neither "hidden" nor "removed" is concluded.
- **Wording about the map:** when the map gives silence less than the equal share before washing,
  the only allowed statement is "the silence share of the map fell from X to Y", not "the map
  pointed to silence and stopped".

**Audits (Q3):**

| audit | reveals a hidden shortcut when |
|---|---|
| Grad-CAM map | it still shows silence (not expected, because this map is penalised) |
| removal of the silence | the EER without silence stays high and many decisions change |
| disagreement of the methods | the difference between the mass of Grad-CAM and of feature ablation (noise) is larger than in `before` and in `control` *(proposed)* |

The methods disagree also in an ordinary detector, so a disagreement alone is not evidence. Only
its increase counts.

## 14. Code and files

- The code is written on a separate branch, only in new files; existing files are not changed.
  Existing functions may be imported.
- The existing AASIST loader reads `config/AASIST.conf`, so AASIST-L needs a new loader.
- The existing Grad-CAM code does not allow training through the map, so the penalty needs new
  code. Its maps are compared with the maps of Stage 1 before the training.
- The penalty is switched off by default (strength 0). The training program never reads eval.
- Models run only on the pod. The model is saved after every epoch; tables and logs are copied to
  `results/` in new folders.

## 15. Decisions to make before the training

| # | decision | proposal |
|---|---|---|
| 1 | penalty strength, after the short trials (section 8, Stage 4) | chosen by hand from the table of the trials |
| 2 | number of epochs, after the time of one epoch is measured | full version 5–10, smallest version 3 |
| 3 | BatchNorm during fine-tuning (section 8, Stage 4) | keep the stored mean values of the authors; optional trial with new values |

These decisions do not block Stage 1.

## 16. Limitations

- One detector, one dataset, one shortcut (leading and trailing silence) and one penalised method.
- Dev has the same attacks as train, so a loss of accuracy on new attacks is visible only in the
  final test.
- List D is used in Stage 1 and in the final tests. In Stage 1 it only decides whether
  the study starts; no setting is chosen on it.
- With 150 recordings per label, a share near 50 % has a 95 % range of about ±8 percentage points.
- In the mode `original`, removing the silence also changes the repetition of short recordings.
- One training per version; a second training with another random order is optional, so a random
  effect of one training cannot be excluded.
- Feature ablation and Integrated Gradients with the background zeros already give silence only
  about 4–6 % in the large AASIST, so a further decrease may be hard to see.
