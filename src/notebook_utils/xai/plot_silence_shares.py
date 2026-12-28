from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS, SILENCE_BAR_COLOR


def plot_silence_shares(
    table: pd.DataFrame,
    file_id: str,
    title: str,
    path: str | Path,
    legend_text: str = "hidden with",
    colors: dict | None = None,
) -> None:
    """For every model of one recording: the share of the time steps that are silence (grey)
    next to the share of the importance in the silence, one bar per background.

    :param table: importance_table.
    :param file_id: Recording to draw.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param legend_text: Words before the background in the legend ("hidden with zeros").
    :param colors: Background -> colour of its bars; None = BACKGROUND_COLORS (e.g.
        {"": GRAD_CAM_COLOR} for Grad-CAM, which has no background).
    """
    colors = BACKGROUND_COLORS if colors is None else colors
    rows = table[table["file_id"] == file_id]
    models = list(dict.fromkeys(rows["model"]))
    backgrounds = list(dict.fromkeys(rows["background"]))
    bars = [("silence (share of the time steps)", SILENCE_BAR_COLOR, "silence_time_share", None)]
    bars += [
        (
            f"importance in silence, {legend_text} {background}".strip(),
            colors[background],
            "silence_importance_share",
            background,
        )
        for background in backgrounds
    ]
    width = 0.8 / len(bars)
    positions = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    for k, (label, color, column, background) in enumerate(bars):
        part = rows if background is None else rows[rows["background"] == background]
        values = part.groupby("model", sort=False)[column].first().reindex(models)
        container = ax.bar(
            positions - 0.4 + width * (k + 0.5), values, width, color=color, label=label
        )
        ax.bar_label(container, fmt="%.0f", fontsize=8, padding=2)
    ax.set_xticks(positions, models)
    ax.set(ylabel="share [%]", ylim=(0, 100))
    ax.legend(loc="upper left", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
