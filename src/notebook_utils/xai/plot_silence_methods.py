from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import (
    BACKGROUND_COLORS,
    GRAD_CAM_COLOR,
    METHOD_TEXT,
    RANDOM_COLOR,
    SILENCE_BAR_COLOR,
)


def plot_silence_methods(table: pd.DataFrame, file_id: str, title: str, path: str | Path) -> None:
    """One panel per model: one horizontal bar per map with its share of the importance in the
    silence, and a dashed line at the share of the time that is silence.

    Bar colours: background colour (zeros / noise) for occlusion and IG, GRAD_CAM_COLOR for
    Grad-CAM, RANDOM_COLOR for the random map.

    :param table: importance_table of all maps with a column "map" ("occlusion", "ig",
        "grad_cam", "random"), in the order of the bars.
    :param file_id: Recording to draw.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    rows = table[table["file_id"] == file_id]
    models = list(dict.fromkeys(rows["model"]))
    n_columns = 2 if len(models) > 1 else 1
    n_rows = int(np.ceil(len(models) / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(6.2 * n_columns, 2.8 * n_rows + 0.6),
        squeeze=False,
        sharex=True,
        layout="constrained",
    )
    for ax, model in zip(axes.flat, models, strict=False):
        part = rows[rows["model"] == model]
        labels = [
            METHOD_TEXT[one] + (f" – {background}" if background else "")
            for one, background in zip(part["map"], part["background"], strict=True)
        ]
        colors = [
            BACKGROUND_COLORS.get(background)
            or (GRAD_CAM_COLOR if one == "grad_cam" else RANDOM_COLOR)
            for one, background in zip(part["map"], part["background"], strict=True)
        ]
        positions = np.arange(len(part))
        container = ax.barh(positions, part["silence_importance_share"], color=colors)
        ax.bar_label(container, fmt="%.0f", fontsize=8, padding=2)
        time_share = part["silence_time_share"].iloc[0]
        ax.axvline(
            time_share,
            color=SILENCE_BAR_COLOR,
            linestyle="--",
            linewidth=1.5,
            label=f"silence in time: {time_share:.0f} %",
        )
        ax.set_yticks(positions, labels, fontsize=9)
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), title=model)
        ax.legend(loc="lower right", fontsize=8)
    for ax in axes.flat[len(models) :]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("share of the importance in the silence [%]")
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
