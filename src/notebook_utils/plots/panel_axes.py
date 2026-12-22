import math

import matplotlib.pyplot as plt


def panel_axes(n: int, panel_width: float, panel_height: float, sharey: bool = False) -> tuple:
    """Figure with n panels: 1 panel alone, otherwise 2 per row.

    :param n: Number of panels.
    :param panel_width: Width of one panel in inches.
    :param panel_height: Height of one panel in inches.
    :param sharey: True = all panels have the same y axis.
    :returns: (figure, list of the n axes); unused places of the grid are hidden.
    """
    ncols = 1 if n == 1 else 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_width * ncols, panel_height * nrows),
        sharey=sharey,
        squeeze=False,
        layout="constrained",
    )
    axes = list(axes.flat)
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]
