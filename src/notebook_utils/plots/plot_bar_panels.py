from pathlib import Path

import pandas as pd

from notebook_utils.plots.panel_axes import panel_axes
from notebook_utils.plots.save_figure import save_figure


def plot_bar_panels(
    panels: dict[str, pd.DataFrame],
    ylabel: str,
    title: str,
    path: str | Path,
    colors: list[str],
    stacked: bool = False,
    sharey: bool = False,
    label_format: str | None = None,
) -> None:
    """Draw one bar chart per panel (bars side by side or stacked) and save it.

    :param panels: Panel title -> table with the x values as index and one column per series.
    :param ylabel: Label of the y axis, with the unit.
    :param title: Title of the figure.
    :param path: Path of the PNG file.
    :param colors: One colour per column, in the order of the columns.
    :param stacked: True = series stacked on top of each other.
    :param sharey: True = all panels have the same y axis.
    :param label_format: Format of the value written above each bar, e.g. "{:.1f}"; None = no
        values. The legend is drawn only when there is more than one series.
    """
    fig, axes = panel_axes(len(panels), 7.0, 4.2, sharey=sharey)
    for ax, (name, data) in zip(axes, panels.items(), strict=True):
        data.plot.bar(ax=ax, stacked=stacked, color=colors, width=0.8, legend=False)
        ax.set_title(name, fontsize=13)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(range(len(data.index)), data.index, rotation=45, ha="right", fontsize=10)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.grid(axis="y", alpha=0.3)
        if label_format is not None:
            for container in ax.containers:
                ax.bar_label(container, fmt=label_format, fontsize=8, padding=1)
    if len(next(iter(panels.values())).columns) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=11)
    fig.suptitle(title, fontsize=14)
    save_figure(fig, path)
