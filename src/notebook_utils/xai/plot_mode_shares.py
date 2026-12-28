from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import MODE_COLORS, MODE_EDGE_COLOR, MODE_LINESTYLES, MODE_TEXT

MODES = ["original", "full"]
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 0.5}


def plot_mode_shares(table: pd.DataFrame, models: list[str], title: str, path: str | Path) -> None:
    """One panel per model: for every map two bars, the mean share in the mode original and in
    the mode full, and the two equal shares as lines (values in the panel title). The y axis
    goes from 0 to 100 % everywhere.

    :param table: mode_share_table of one group (e.g. label "all").
    :param models: Models in the order of the panels.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    n_columns = 2
    n_rows = int(np.ceil(len(models) / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(6.5 * n_columns + 2.0, 3.4 * n_rows + 0.6),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    width = 0.38
    for ax, model in zip(axes.flat, models, strict=True):
        part = table[table["model"] == model]
        positions = np.arange(len(part))
        for k, mode in enumerate(MODES):
            container = ax.bar(
                positions + width * (k - 0.5),
                part[mode],
                width,
                color=MODE_COLORS[mode],
                edgecolor=MODE_EDGE_COLOR,
                linewidth=0.8,
                label=MODE_TEXT[mode],
            )
            # a white box behind the value, so a line through it does not hide it
            ax.bar_label(container, fmt="%.0f", fontsize=7, padding=1, bbox=LABEL_BOX)
        for mode in MODES:
            ax.axhline(
                part[f"equal_{mode}"].iloc[0],
                color=MODE_EDGE_COLOR,
                linestyle=MODE_LINESTYLES[mode],
                linewidth=1.3,
                label=f"equal share, {MODE_TEXT[mode]}",
            )
        ax.set_xticks(positions, [name.replace(" – ", "\n") for name in part["map"]], fontsize=8)
        ax.set(ylim=(0, 100), xlim=(-0.6, positions[-1] + 0.6))
        equal = ", ".join(f"{mode} {part[f'equal_{mode}'].iloc[0]:.1f} %" for mode in MODES)
        ax.set_title(f"{model} – equal share: {equal}", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("share on the silence [%]")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
