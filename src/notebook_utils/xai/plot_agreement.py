from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS, GRAD_CAM_COLOR, SILENCE_BAR_COLOR


def plot_agreement(
    agreements: pd.DataFrame,
    models: list[str],
    title: str,
    path: str | Path,
    with_silence: bool = True,
) -> None:
    """One panel per model: one bar per map with its agreement, the value at every bar, a line
    at 0 and the y axis from -1 to 1. With with_silence a dashed line at the agreement of the
    silence length.

    Colours as in 14b-14j: background zeros green, noise orange, Grad-CAM purple.

    :param agreements: agreement_table of one label.
    :param models: Models in the order of the panels.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param with_silence: True = draw the silence length (speech).
    """
    n_columns = 2
    n_rows = int(np.ceil(len(models) / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(6.5 * n_columns + 1.5, 3.4 * n_rows + 0.6),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    for ax, model in zip(axes.flat, models, strict=True):
        part = agreements[agreements["model"] == model]
        names = part["map"].tolist()
        colors = [BACKGROUND_COLORS.get(name.split(" – ")[-1], GRAD_CAM_COLOR) for name in names]
        positions = np.arange(len(names))
        container = ax.bar(positions, part["agreement"], 0.7, color=colors)
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        ax.axhline(0, color="black", linewidth=0.8)
        panel_title = model
        if with_silence:
            silence = part["silence_agreement"].iloc[0]
            ax.axhline(silence, color=SILENCE_BAR_COLOR, linestyle="--", linewidth=1.5)
            panel_title += f" – silence length {silence:.2f}"
        ax.set_xticks(positions, [name.replace(" – ", "\n") for name in names], fontsize=8)
        ax.set(ylim=(-1, 1), xlim=(-0.6, len(names) - 0.4))
        ax.set_title(panel_title, fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("agreement (Spearman)")
    if with_silence:
        line = plt.Line2D([], [], color=SILENCE_BAR_COLOR, linestyle="--", label="silence length")
        fig.legend(handles=[line], loc="outside right upper", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
