from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS, LABEL_TEXT, SILENCE_BAR_COLOR
from notebook_utils.xai.value_label import value_label


def plot_accuracy(table: pd.DataFrame, title: str, path: str | Path) -> None:
    """How exact IG is: for every model and recording the score difference (grey) next to the
    sum of the map (background colour), one panel per background, values above the bars.

    Equal bars = the map adds up to the score difference.

    :param table: accuracy_table.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    backgrounds = list(dict.fromkeys(table["background"]))
    fig, axes = plt.subplots(
        len(backgrounds), 1, figsize=(15, 3.6 * len(backgrounds) + 0.6), layout="constrained"
    )
    axes = np.atleast_1d(axes)
    for ax, background in zip(axes, backgrounds, strict=True):
        part = table[table["background"] == background]
        positions = np.arange(len(part))
        bars = [
            ("score difference (recording - background)", SILENCE_BAR_COLOR, "score_difference"),
            ("sum of the map", BACKGROUND_COLORS[background], "map_sum"),
        ]
        for k, (label, color, column) in enumerate(bars):
            container = ax.bar(
                positions - 0.2 + 0.4 * k, part[column], 0.4, color=color, label=label
            )
            ax.bar_label(
                container, labels=[value_label(v) for v in part[column]], fontsize=7, padding=2
            )
        ax.axhline(0, color="black", linewidth=0.8)
        names = [
            f"{m}\n{LABEL_TEXT[label]}"
            for m, label in zip(part["model"], part["label"], strict=True)
        ]
        ax.set_xticks(positions, names, fontsize=9)
        ax.set(title=f"background: {background}", ylabel="score")
        ax.margins(y=0.12)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
