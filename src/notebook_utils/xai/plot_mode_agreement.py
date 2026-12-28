from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import (
    LABEL_TEXT,
    MODE_COLORS,
    MODE_EDGE_COLOR,
    MODE_LINESTYLES,
    MODE_TEXT,
)

MODES = ["original", "full"]
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 0.5}


def plot_mode_agreement(
    table: pd.DataFrame, map_names: list[str], title: str, path: str | Path
) -> None:
    """One panel per label: for every map two bars, the mean agreement over the models in the
    mode original and in the mode full, and the silence length of both modes as lines (values in
    the panel title). The y axis goes from -1 to 1, with a line at 0.

    :param table: mode_ranking_table.
    :param map_names: Maps in the order of the bars (always the same, not the ranking).
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    labels = list(dict.fromkeys(table["label"]))
    fig, axes = plt.subplots(
        1, len(labels), figsize=(7.0 * len(labels) + 2.0, 4.2), sharey=True, layout="constrained"
    )
    width = 0.38
    positions = np.arange(len(map_names))
    for ax, label in zip(np.atleast_1d(axes), labels, strict=True):
        part = table[table["label"] == label].set_index("map")
        for k, mode in enumerate(MODES):
            container = ax.bar(
                positions + width * (k - 0.5),
                part.loc[map_names, f"mean_{mode}"],
                width,
                color=MODE_COLORS[mode],
                edgecolor=MODE_EDGE_COLOR,
                linewidth=0.8,
                label=MODE_TEXT[mode],
            )
            # a white box behind the value, so a line through it does not hide it
            ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2, bbox=LABEL_BOX)
        silence = part.loc["silence length"]
        for mode in MODES:
            ax.axhline(
                silence[f"mean_{mode}"],
                color=MODE_EDGE_COLOR,
                linestyle=MODE_LINESTYLES[mode],
                linewidth=1.3,
                label=f"silence length, {MODE_TEXT[mode]}",
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(positions, [name.replace(" – ", "\n") for name in map_names], fontsize=8)
        ax.set(ylim=(-1, 1), xlim=(-0.6, len(map_names) - 0.4))
        lengths = ", ".join(f"{mode} {silence[f'mean_{mode}']:.2f}" for mode in MODES)
        ax.set_title(f"{LABEL_TEXT[label]} – silence length: {lengths}", fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("mean agreement (Spearman)")
    handles, legend_labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside right upper", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
