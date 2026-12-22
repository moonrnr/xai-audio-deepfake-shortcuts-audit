from pathlib import Path

import pandas as pd

from notebook_utils.plots.panel_axes import panel_axes
from notebook_utils.plots.save_figure import save_figure


def plot_pie_panels(shares: pd.DataFrame, title: str, path: str | Path, colors: list[str]) -> None:
    """Draw one pie per row of shares, with the shares (%) in a legend under each pie, and save it.

    :param shares: One row per panel (its name is the panel title), one column per category,
        values in %.
    :param title: Title of the figure.
    :param path: Path of the PNG file.
    :param colors: One colour per column, in the order of the columns.
    """
    fig, axes = panel_axes(len(shares), 4.6, 5.2)
    for ax, (name, row) in zip(axes, shares.iterrows(), strict=True):
        wedges, _ = ax.pie(
            row.to_numpy(),
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops={"edgecolor": "white"},
        )
        ax.set_title(name, fontsize=13)
        labels = [f"{category}: {value:.1f}%" for category, value in row.items()]
        ax.legend(wedges, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), fontsize=10)
    fig.suptitle(title, fontsize=14)
    save_figure(fig, path)
