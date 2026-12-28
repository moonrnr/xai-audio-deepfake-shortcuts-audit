from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS, GRAD_CAM_COLOR


def plot_agreement_example(
    example: pd.DataFrame, map_name: str, title: str, path: str | Path
) -> None:
    """One dot per recording: x = share on the silence, y = size of the change of the score.

    :param example: agreement_example.
    :param map_name: Name of the map (map_text), it gives the colour of the dots.
    :param title: Title of the chart.
    :param path: Path of the PNG file.
    """
    color = BACKGROUND_COLORS.get(map_name.split(" – ")[-1], GRAD_CAM_COLOR)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(example["share"], example["size"], color=color, edgecolor="black", s=40)
    ax.set_xlabel("share on the silence [%]")
    ax.set_ylabel("size of the change of the score")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, path)
