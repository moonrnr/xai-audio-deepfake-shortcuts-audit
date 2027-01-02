from pathlib import Path

import pandas as pd

from notebook_utils.plots.panel_axes import panel_axes
from notebook_utils.plots.save_figure import save_figure


def plot_guide_bars(
    panels: dict[str, tuple[pd.Series, float]],
    title: str,
    path: str | Path,
    color: str,
    ylabels: dict[str, str] | None = None,
    xlabel: str | None = None,
) -> None:
    """One bar chart per panel with a dashed guide line, the value above every bar; one legend
    below the panels.

    :param panels: Panel title (with the guide value) -> (values with the x labels as index,
        guide value).
    :param title: Title of the figure.
    :param path: Path of the PNG file.
    :param color: Colour of the bars.
    :param ylabels: Panel title -> label of its y axis, with the unit; None = no y labels.
    :param xlabel: Label of every x axis; None = no x label.
    """
    fig, axes = panel_axes(len(panels), 7.0, 4.2)
    for ax, (name, (values, guide)) in zip(axes, panels.items(), strict=True):
        bars = ax.bar(range(len(values)), values.to_numpy(), color=color, width=0.8)
        ax.bar_label(bars, fmt="{:.2f}", fontsize=8, padding=1)
        ax.axhline(guide, color="black", linestyle="--", linewidth=1, label="guide value")
        ax.set_xticks(range(len(values)), values.index, rotation=45, ha="right", fontsize=10)
        ax.set_title(name, fontsize=13)
        if ylabels is not None:
            ax.set_ylabel(ylabels[name], fontsize=11)
        if xlabel is not None:
            ax.set_xlabel(xlabel, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    # one legend below the panels, so that it covers no bar
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", fontsize=11)
    fig.suptitle(title, fontsize=14)
    save_figure(fig, path)
