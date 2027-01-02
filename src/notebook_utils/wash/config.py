"""Names, colours and limits of notebook 19a (Stage 1 of docs/wash_fine_tuning_plan.md)."""

from notebook_utils.xai.config import MODEL_COLORS as XAI_MODEL_COLORS

# names of the two models in the texts, tables and charts
MODEL_TEXT = {"aasist_l": "AASIST-L", "aasist": "large AASIST"}

# colours of the models: the large AASIST as in notebook 16a, AASIST-L Okabe-Ito vermillion
MODEL_COLORS = {"aasist_l": "#D55E00", "aasist": XAI_MODEL_COLORS["aasist"]}

# chart 4: AASIST-L with all 300 recordings, AASIST-L and the large AASIST with the same 50
MASS_COLORS = ["#D55E00", "#F0E442", XAI_MODEL_COLORS["aasist"]]

# the recordings with silence (dark grey) and without silence (light grey)
SILENCE_COLORS = {"with silence": "0.3", "without silence": "0.75"}

# number of recordings of list A (plan, section 3): one Grad-CAM map per recording and epoch
LIST_A_RECORDINGS = 5160

# step 1 and step 2: largest allowed difference of a score, and of a map cell in % of the
# largest cell of the map
SCORE_TOLERANCE = 0.001
MAP_TOLERANCE_PCT = 1.0

# names of the timed maps in the table of step 5
MAP_TEXT = {
    "grad_cam": "Grad-CAM",
    "ig_20": "IG, 20 steps",
    "ig_50": "IG, 50 steps",
    "ig_200": "IG, 200 steps",
    "feature_ablation": "feature ablation",
}

# the two runs of the full fine-tuning (notebooks 19g, 19h and 19i): washed (with the penalty)
# Okabe-Ito blue, control (without the penalty) Okabe-Ito orange
RUN_COLORS = {"washed": "#0072B2", "control": "#E69F00"}

# the two methods of the disagreement audit (notebook 19i, figure 03): not the colours of the
# three models (grey, blue, orange); feature ablation Okabe-Ito green, Grad-CAM Okabe-Ito pink
METHOD_COLORS = {"feature_ablation": "#009E73", "grad_cam": "#CC79A7"}
