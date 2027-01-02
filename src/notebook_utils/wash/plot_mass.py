from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import LABEL_TEXT, SILENCE_BAR_COLOR


def plot_mass(summary: pd.DataFrame, colors: list[str], title: str, path: str | Path) -> None:
    """Mean mass of the maps: one group of bars per label, one bar per series, the value above
    every bar and a short dashed line over every bar at the mean equal share of its recordings.
    The y axis goes from 0 to 100 %.

    :param summary: Rows with series (name of the bar), label, mass_mean_pct,
        equal_share_mean_pct; the series in the order of the bars.
    :param colors: One colour per series.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    series = list(dict.fromkeys(summary["series"]))
    labels = list(dict.fromkeys(summary["label"]))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for k, (name, color) in enumerate(zip(series, colors, strict=True)):
        rows = summary[summary["series"] == name].set_index("label").loc[labels]
        positions = np.arange(len(labels)) - 0.4 + width * (k + 0.5)
        bars = ax.bar(
            positions,
            rows["mass_mean_pct"],
            width,
            color=color,
            edgecolor="0.3",
            linewidth=0.4,
            label=name,
        )
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.hlines(
            rows["equal_share_mean_pct"],
            positions - width / 2,
            positions + width / 2,
            color=SILENCE_BAR_COLOR,
            linestyle="--",
            linewidth=1.5,
            label="equal share of the recordings" if k == 0 else None,
        )
    ax.set_xticks(np.arange(len(labels)), [LABEL_TEXT[label] for label in labels])
    ax.set(ylim=(0, 100), ylabel="mass: share of the importance on the silence [%]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
