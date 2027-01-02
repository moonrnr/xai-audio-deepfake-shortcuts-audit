from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure


def plot_pair_differences(
    data: pd.DataFrame,
    colors: list[str],
    ylabel: str,
    xlabel: str,
    title: str,
    path: str | Path,
) -> None:
    """One group of two bars per row of data, the value above every bar and above every group
    the difference "difference X pp" (first column minus second column). The y axis starts at 0
    and ends 30 % above the highest bar, so that the texts do not touch the frame. One legend of
    the two columns below the chart.

    :param data: One row per group (the index = the names under the groups), two columns (the
        names of the two bars, in %).
    :param colors: One colour per column, in the order of the columns.
    :param ylabel: Label of the y axis, with the unit.
    :param xlabel: Label of the x axis.
    :param title: Title of the figure.
    :param path: Path of the PNG file.
    """
    first, second = data.columns
    x = np.arange(len(data))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    for offset, column, color in zip((-width / 2, width / 2), data.columns, colors, strict=True):
        bars = ax.bar(x + offset, data[column].to_numpy(), width, color=color, label=column)
        ax.bar_label(bars, fmt="{:.1f}", fontsize=9, padding=2)
    top = data.to_numpy().max()
    for position, (_, row) in zip(x, data.iterrows(), strict=True):
        ax.text(
            position,
            row.max() + 0.09 * top,
            f"difference {row[first] - row[second]:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_xticks(x, data.index, fontsize=10)
    ax.set_ylim(0, 1.3 * top)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.legend(loc="outside lower center", ncol=2, fontsize=11)
    fig.suptitle(title, fontsize=13)
    save_figure(fig, path)
