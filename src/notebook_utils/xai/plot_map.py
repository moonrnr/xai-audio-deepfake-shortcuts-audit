import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh

from notebook_utils.xai.config import MAP_CMAP, MAX_HZ, NAN_COLOR


def plot_map(
    ax: Axes, values: np.ndarray, hz_edges, s_edges, limit: float, x_end: float
) -> QuadMesh:
    """Draw one map as coloured cells between their edges (pcolormesh).

    Works for any cells: the common grid (16 x 41), a raw IG result (257 x frames with
    stft_edges), Grad-CAM cells with other edges, a strip of only time or only frequency (one
    row or one column) and empty cells (NaN, drawn in NAN_COLOR). Colours: MAP_CMAP from -limit
    (blue) through 0 (white) to +limit (red); larger values get the end colour.

    :param ax: Axes to draw on.
    :param values: Map of shape (rows, columns).
    :param hz_edges: rows + 1 edges in Hz.
    :param s_edges: columns + 1 edges in seconds.
    :param limit: End of the colour scale (colour_limit).
    :param x_end: End of the time axis in seconds (end of the model input).
    :returns: The drawn cells (for the colour bar).
    """
    cmap = plt.get_cmap(MAP_CMAP).with_extremes(bad=NAN_COLOR)
    mesh = ax.pcolormesh(
        s_edges,
        hz_edges,
        np.ma.masked_invalid(values),
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
        rasterized=True,
    )
    ax.set_xlim(0, x_end)
    ax.set_ylim(0, MAX_HZ)
    return mesh
