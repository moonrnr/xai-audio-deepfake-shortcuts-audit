"""Outcome names, colours and colour maps of the figures of notebook 13c.

Colours are from the Okabe-Ito palette (colour-blind safe); the same category always has the same
colour in every figure.
"""

# decision outcome: (matches_label_before, matches_label_after) -> name, in the order of the
# figures and tables
OUTCOMES = {
    (True, True): "stays correct",
    (True, False): "becomes wrong",
    (False, True): "becomes correct",
    (False, False): "stays wrong",
}

# "correct" outcomes in blue, "wrong" outcomes in warm colours
OUTCOME_COLORS = {
    "stays correct": "#56B4E9",
    "becomes wrong": "#D55E00",
    "becomes correct": "#0072B2",
    "stays wrong": "#E69F00",
}

LABEL_COLORS = {"bonafide": "#009E73", "spoof": "#CC79A7"}
MODE_COLORS = {"original": "#555555", "full": "#E69F00"}
VARIANT_COLORS = {"sonics_5s": "#56B4E9", "sonics_120s": "#0072B2"}

# colour of bars with only one series
BAR_COLOR = "#0072B2"

# colour maps: sequential for decisions changed (%), diverging for accuracy change (pp; red =
# worse, blue = better, centred at 0)
CHANGED_CMAP = "cividis"
ACCURACY_CMAP = "RdBu"
