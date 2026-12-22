from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def save_figure(fig: Figure, path: str | Path) -> None:
    """Save a figure as PNG (200 dpi, tight bounding box) and show it in the notebook.

    :param fig: The figure.
    :param path: Path of the PNG file.
    """
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()
