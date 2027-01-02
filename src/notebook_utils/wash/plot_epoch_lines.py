from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from notebook_utils.plots.save_figure import save_figure


def plot_epoch_lines(
    panels: dict[str, pd.DataFrame],
    ylabels: dict[str, str],
    title: str,
    path: str | Path,
    colors: dict[str, str],
    same_axis: tuple[str, ...] = (),
) -> None:
    """Small line charts, 3 per row: the epochs on the x axis, one line with points per column.
    Every y axis goes from 0 to 10 % above its highest value; the panels in same_axis share one
    y axis. Every panel has its own y label. One legend below.

    :param panels: Panel title -> table with the epochs as index and one column per run.
    :param ylabels: Panel title -> label of its y axis, with the unit.
    :param title: Title of the figure.
    :param path: Path of the PNG file.
    :param colors: Column -> colour.
    :param same_axis: Titles of the panels with the same y axis.
    """
    rows = -(-len(panels) // 3)
    fig, axes = plt.subplots(rows, 3, figsize=(15, 3.8 * rows), squeeze=False, layout="constrained")
    axes = list(axes.flat)
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    for ax, (name, data) in zip(axes, panels.items(), strict=False):
        for column in data.columns:
            ax.plot(data.index, data[column], marker="o", color=colors[column], label=column)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabels[name])
        ax.set_xticks(data.index)
        ax.grid(alpha=0.3)
    # every y axis from 0 to 10 % above its highest value (the panels of same_axis: their highest)
    shared = max((panels[name].to_numpy().max() for name in same_axis), default=0.0)
    for ax, (name, data) in zip(axes, panels.items(), strict=False):
        top = shared if name in same_axis else data.to_numpy().max()
        ax.set_ylim(0, 1.1 * top)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=11)
    fig.suptitle(title, fontsize=14)
    save_figure(fig, path)
