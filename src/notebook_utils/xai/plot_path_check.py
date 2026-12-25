from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS, LABEL_LINESTYLES, LABEL_TEXT


def plot_path_check(table: pd.DataFrame, title: str, path: str | Path) -> None:
    """Score on the way of Integrated Gradients: one panel per model, one line per recording and
    background (colour = background, line style = recording), the score 0 as a black line.

    The points of a are drawn at equal distances, so 0, 0.001 and 0.01 do not lie on top of each
    other; their values are written on the x axis. Every panel has its own y axis. One legend
    for all panels, outside on the right, so that it covers no line.

    :param table: read_path_check of several models (model, label, background, alpha, score).
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    models = list(dict.fromkeys(table["model"]))
    alphas = sorted(table["alpha"].unique())
    n_columns = 3
    n_rows = int(np.ceil(len(models) / n_columns))
    fig, axes = plt.subplots(
        n_rows, n_columns, figsize=(15, 3.6 * n_rows + 0.6), squeeze=False, layout="constrained"
    )
    for ax, model_name in zip(axes.flat, models, strict=False):
        part = table[table["model"] == model_name]
        for (label, background), line in part.groupby(["label", "background"], sort=False):
            line = line.sort_values("alpha")
            ax.plot(
                [alphas.index(alpha) for alpha in line["alpha"]],
                line["score"],
                marker="o",
                markersize=4,
                color=BACKGROUND_COLORS[background],
                linestyle=LABEL_LINESTYLES[label],
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(alphas)), [f"{alpha:g}" for alpha in alphas])
        ax.set(title=model_name, xlabel="a (share of the recording)", ylabel="score")
    for ax in axes.flat[len(models) :]:
        ax.set_visible(False)
    labels = list(dict.fromkeys(table["label"]))
    handles = [
        Line2D([], [], color=BACKGROUND_COLORS[background], label=f"background: {background}")
        for background in dict.fromkeys(table["background"])
    ] + [
        Line2D([], [], color="0.4", linestyle=LABEL_LINESTYLES[label], label=LABEL_TEXT[label])
        for label in labels
    ]
    handles.append(Line2D([], [], color="black", linewidth=0.8, label="score 0 (decision changes)"))
    fig.legend(handles=handles, loc="outside right upper", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
