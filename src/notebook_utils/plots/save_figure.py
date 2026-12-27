from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def save_figure(fig: Figure, path: str | Path, dpi: int = 200) -> None:
    """Save a figure as PNG (tight bounding box) and show it in the notebook.

    :param fig: The figure.
    :param path: Path of the PNG file.
    :param dpi: Resolution (dots per inch).
    """
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.show()
