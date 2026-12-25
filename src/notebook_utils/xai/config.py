"""Colours and limits of the figures of the XAI notebooks (14b-14i)."""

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
METHOD_TEXT = {"occlusion": "occlusion", "ig": "IG", "grad_cam": "Grad-CAM", "random": "random map"}

# labels of the recordings as written in titles
LABEL_TEXT = {"bonafide": "bona fide", "spoof": "spoof", "fake": "fake", "real": "real"}

# notebook 14j: bars of Integrated Gradients with 50, 200 and 500 steps (light to dark grey = more
# steps; not the colours of the backgrounds or of the maps)
STEPS_COLORS = {50: "0.8", 200: "0.55", 500: "0.25"}

# notebook 14j: line style of the recordings in the path check (the colour is the background)
LABEL_LINESTYLES = {"bonafide": "-", "spoof": "--", "fake": "-", "real": "--"}

# notebook 15a: all recordings of the list (dark grey) next to the drawn ones (light grey)
SAMPLE_COLORS = {"all": "0.3", "drawn": "0.75"}
