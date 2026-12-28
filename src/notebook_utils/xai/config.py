"""Colours and limits of the figures of the XAI notebooks (14b-14j, 15a-15g)."""

from main_study_explainer.config import SAMPLE_RATE_HZ

# maps: diverging colour map centred at 0 (red = plus, blue = minus); empty cells (NaN, e.g.
# Grad-CAM outside its layer) in light grey
MAP_CMAP = "RdBu_r"
NAN_COLOR = "lightgrey"

# spectrogram of the model input: dB relative to its loudest value (0 dB), floor DB_RANGE below
SPECTROGRAM_CMAP = "viridis"
DB_RANGE = 80.0

# colour limit of the maps: this percentile of the absolute values (larger values get the end
# colour and an arrow on the colour bar)
COLOUR_PERCENTILE = 99.0

# highest frequency of every panel (Nyquist frequency at 16 kHz)
MAX_HZ = SAMPLE_RATE_HZ / 2

# resolution of the saved figures (the same as save_figure)
FIGURE_DPI = 200

# zeros and noise background in every chart (Okabe-Ito: bluish green and orange, so they are not
# mixed up with the red and blue of the maps); the same colours in all XAI notebooks
BACKGROUND_COLORS = {"zeros": "#009E73", "noise": "#E69F00"}

# Grad-CAM has no background: one colour for its bars in the charts (Okabe-Ito reddish purple,
# not the green and orange of the backgrounds, not the red and blue of the maps)
GRAD_CAM_COLOR = "#CC79A7"

# notebook 14g (old and new grid rule): raw result light grey, old rule dark grey, new rule
# GRAD_CAM_COLOR
RAW_COLOR = "0.75"
OLD_RULE_COLOR = "0.3"

# boxes around the strongest cells: the red and blue ends of MAP_CMAP (plus, minus)
BOX_COLORS = {"plus": "#B2182B", "minus": "#2166AC"}

# number of strongest cells with a box, and the grey spectrogram under the boxes (loud = dark)
N_STRONGEST = 10
GREY_CMAP = "gray_r"

# silence outside the speech bounds in the charts (light grey) and the silence bar of chart 4
SILENCE_COLOR = "0.88"
SILENCE_BAR_COLOR = "0.55"

# notebook 14i: the random map (bars) and the range of similarity by chance (band behind the
# bars), in the greys of the silence
RANDOM_COLOR = SILENCE_BAR_COLOR
CHANCE_COLOR = SILENCE_COLOR

# names of the maps as written in the charts of notebook 14i
METHOD_TEXT = {
    "occlusion": "occlusion",
    "ig": "IG",
    "grad_cam": "Grad-CAM",
    "random": "random map",
    # notebook 16a
    "feature_ablation": "feature ablation",
    "ig_200": "IG",
    "grad_cam_frequency": "Grad-CAM – frequency",
}

# labels of the recordings as written in titles
LABEL_TEXT = {"bonafide": "bona fide", "spoof": "spoof", "fake": "fake", "real": "real"}

# notebook 14j: bars of Integrated Gradients with 50, 200 and 500 steps (light to dark grey = more
# steps; not the colours of the backgrounds or of the maps)
STEPS_COLORS = {50: "0.8", 200: "0.55", 500: "0.25"}

# notebook 14j: line style of the recordings in the path check (the colour is the background)
LABEL_LINESTYLES = {"bonafide": "-", "spoof": "--", "fake": "-", "real": "--"}

# notebook 15a: all recordings of the list (dark grey) next to the drawn ones (light grey)
SAMPLE_COLORS = {"all": "0.3", "drawn": "0.75"}

# notebooks 15c-15g: the version of the recordings after the modification (run 04) and its
# column title; before = the version "identity" (run 03)
AFTER_VARIANT = {"speech": "trim_both", "song": "lowpass_3000"}
AFTER_TEXT = {"speech": "after: silence removed", "song": "after: above 3000 Hz removed"}

# notebooks 17a-17d: resolution of the figures; the whole recording of up to 10 s in the right
# column gives a PNG file over 1000 KB at 200 dpi
ORIGINAL_FULL_DPI = 140

# notebooks 17a-17d: the part of the common time axis without data (the recording has ended, or
# the mode original cut it): thin diagonal lines on a very light background, not like the grey of
# empty cells (NAN_COLOR) or the white of "almost nothing"; not drawn if shorter than one cell
NO_DATA_STYLE = {"facecolor": "0.97", "edgecolor": "0.6", "hatch": "////", "linewidth": 0}
NO_DATA_TEXT = "no data here, only to keep the same time scale"
NO_DATA_MIN_S = 0.1

# notebooks 18a-18b: the two modes of the model input next to each other. Original = dark grey bars
# and dashed lines, full = white bars with a dark grey edge and dotted lines; not the colours of the
# models, the backgrounds or Grad-CAM
MODE_TEXT = {"original": "mode original", "full": "mode full"}
MODE_COLORS = {"original": "0.3", "full": "white"}
MODE_EDGE_COLOR = "0.3"
MODE_LINESTYLES = {"original": "--", "full": ":"}

# names of the datasets as written in titles
DATASET_TEXT = {
    "01_asvspoof_2019": "ASVspoof 2019 LA",
    "02_asvspoof_2021_la": "ASVspoof 2021 LA",
    "03_asvspoof_2021_df": "ASVspoof 2021 DF",
    "04_in_the_wild": "In-the-Wild",
    "05_sonics": "SONICS",
}

# notebook 16a: colour of every model in the bar charts (Okabe-Ito). Two blues for aasist and
# rawnet2, two warm colours for the wav2vec models; SONICS as in notebook 13c (VARIANT_COLORS).
# Not the green, orange and purple of the backgrounds and of Grad-CAM.
MODEL_COLORS = {
    "aasist": "#0072B2",
    "rawnet2": "#56B4E9",
    "wav2vec_la": "#D55E00",
    "wav2vec_df": "#F0E442",
    "sonics_5s": "#56B4E9",
    "sonics_120s": "#0072B2",
}

# notebook 16a: the maps whose share of importance on the shortcut is measured, in the order of
# the tables and charts: (map name, background); SONICS Grad-CAM only frequency (Grad-CAM time
# shows no frequencies)
SHORTCUT_MAPS = {
    "speech": [
        ("feature_ablation", "zeros"),
        ("feature_ablation", "noise"),
        ("ig_200", "zeros"),
        ("ig_200", "noise"),
        ("grad_cam", None),
    ],
    "song": [
        ("feature_ablation", "zeros"),
        ("feature_ablation", "noise"),
        ("ig_200", "zeros"),
        ("ig_200", "noise"),
        ("grad_cam_frequency", None),
    ],
}

# notebook 16a: the lowest frequency of the shortcut of the songs (lowpass_3000 removes it)
SHORTCUT_LOW_HZ = 3000.0

# notebook 16b: the words of the verdicts (whole range above 0, 0 in the range, whole range
# below 0); speech compares with the silence length, songs with 0
VERDICT_WORDS = {
    "speech": ("better", "not clear", "worse"),
    "song": ("agrees", "not clear", "opposite"),
}
