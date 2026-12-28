import numpy as np
from matplotlib.axes import Axes

from notebook_utils.xai.config import BOX_COLORS


def plot_signed_bars(ax: Axes, values, edges, vertical: bool = True) -> None:
    """Bars between their edges: red above 0, blue below 0 (the ends of the map colours), a
    line at 0. Empty values (NaN) get no bar.

    Used for the Grad-CAM results that have only time or only frequency, so they are not drawn
    as coloured strips over the whole height or width.

    :param ax: Axes to draw on.
    :param values: One value per bar (any shape with one value per cell, e.g. (1, 41)).
    :param edges: Number of values + 1 edges (seconds or Hz).
    :param vertical: True = bars go up and down over the x axis (time); False = bars go left and
        right over the y axis (frequency).
    """
    values = np.ravel(np.asarray(values, dtype=float))
    edges = np.asarray(edges, dtype=float)
    keep = ~np.isnan(values)
    starts, widths, values = edges[:-1][keep], np.diff(edges)[keep], values[keep]
    colors = np.where(values >= 0, BOX_COLORS["plus"], BOX_COLORS["minus"])
    if vertical:
        ax.bar(starts, values, widths, align="edge", color=colors, linewidth=0)
        ax.axhline(0, color="black", linewidth=0.8)
    else:
        ax.barh(starts, values, widths, align="edge", color=colors, linewidth=0)
        ax.axvline(0, color="black", linewidth=0.8)
