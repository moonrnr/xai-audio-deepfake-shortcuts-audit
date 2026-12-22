from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from notebook_utils.plots.panel_axes import panel_axes
from notebook_utils.plots.save_figure import save_figure


def plot_heatmap_panels(
    panels: dict[str, pd.DataFrame],
    title: str,
    cbar_label: str,
    path: str | Path,
    cmap: str,
    centered: bool = False,
) -> None:
    """Draw one heatmap per panel with the values (1 decimal) in the cells and save it.

    All panels share one colour scale; an empty cell (NaN) stays white and shows "–".

    :param panels: Panel title -> table (rows and columns of the heatmap).
    :param title: Title of the figure.
    :param cbar_label: Label of the colour bar, with the unit.
    :param path: Path of the PNG file.
    :param cmap: Name of the matplotlib colour map.
    :param centered: True = colour scale symmetric around 0 (for a diverging colour map).
    """
    values = np.concatenate([data.to_numpy(dtype=float).ravel() for data in panels.values()])
    if centered:
        limit = np.nanmax(np.abs(values))
        norm = Normalize(-limit, limit)
    else:
        norm = Normalize(np.nanmin(values), np.nanmax(values))
    colormap = plt.get_cmap(cmap)
    first = next(iter(panels.values()))
    width = 1.2 + 0.8 * len(first.columns)
    fig, axes = panel_axes(len(panels), width, 1.4 + 0.45 * len(first.index))
    for ax, (name, data) in zip(axes, panels.items(), strict=True):
        cells = data.to_numpy(dtype=float)
        image = ax.imshow(cells, cmap=colormap, norm=norm, aspect="auto")
        ax.set_xticks(range(len(data.columns)), data.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(data.index)), data.index)
        for (i, j), value in np.ndenumerate(cells):
            if np.isnan(value):
                ax.text(j, i, "–", ha="center", va="center", fontsize=9)
                continue
            red, green, blue, _ = colormap(norm(value))
            dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.5
            color = "white" if dark else "black"
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=9, color=color)
        ax.set_title(name, fontsize=13)
    fig.colorbar(image, ax=axes, label=cbar_label, shrink=0.9)
    fig.suptitle(title, fontsize=14)
    save_figure(fig, path)
