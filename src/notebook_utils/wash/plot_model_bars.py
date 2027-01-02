from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from notebook_utils.plots.save_figure import save_figure


def plot_model_bars(
    panels: dict[str, pd.Series],
    colors: list[str],
    title: str,
    path: str | Path,
    names: list[str] | None = None,
    ylabels: dict[str, str] | None = None,
    xlabel: str | None = None,
) -> None:
    """Small bar charts side by side in one row: one bar per model, the value above every bar,
    every y axis from 0 with 20 % space above the highest bar, one legend of the models below the
    panels (or the names of the models under the bars, then no legend).

    :param panels: Panel title -> values with the models as index, the same
        models in the same order in every panel.
    :param colors: One colour per model, in the order of the models.
    :param title: Title of the figure.
    :param path: Path of the PNG file.
    :param names: Names of the models written horizontally under the bars, in the order of the
        models; None = no names under the bars and one legend below the panels.
    :param ylabels: Panel title -> label of its y axis, with the unit; None = no y labels.
    :param xlabel: Label of every x axis; None = no x label.
    """
    n = len(panels)
    # wider panels with the names under the bars, so that the names do not touch each other
    width = 4.6 if names is None else 5.6
    fig, axes = plt.subplots(1, n, figsize=(width * n, 4.2), squeeze=False, layout="constrained")
    for ax, (name, values) in zip(axes[0], panels.items(), strict=True):
        bars = ax.bar(range(len(values)), values.to_numpy(), color=colors, label=list(values.index))
        ax.bar_label(bars, fmt="{:.1f}", fontsize=9, padding=2)
        if names is None:
            ax.set_xticks([])
        else:
            ax.set_xticks(range(len(values)), names, fontsize=10)
        ax.set_ylim(0, 1.2 * max(values.max(), 0) or 1)
        ax.set_title(name, fontsize=12)
        if ylabels is not None:
            ax.set_ylabel(ylabels[name], fontsize=11)
        if xlabel is not None:
            ax.set_xlabel(xlabel, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    if names is None:
        # one legend below the panels, so that it covers no bar
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=11)
    fig.suptitle(title, fontsize=13)
    save_figure(fig, path)
