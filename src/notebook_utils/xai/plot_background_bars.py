from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS, LABEL_TEXT
from notebook_utils.xai.value_label import value_label


def plot_background_bars(
    table: pd.DataFrame,
    column: str,
    ylabel: str,
    title: str,
    path: str | Path,
    legend_text: str = "background:",
    extra: str | None = None,
) -> None:
    """One group of bars per model and recording, one bar per background, the value above
    every bar. The y axis always shows 0 and every value, also a negative one.

    :param table: One row per model, recording and background (e.g. similarity_table).
    :param column: Column with the values of the bars (e.g. "spearman").
    :param ylabel: Label of the y axis.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param legend_text: Words before the background in the legend ("background: zeros").
    :param extra: Column that splits the groups further (e.g. "axis": "time" / "frequency"),
        written under the group (wrapped after 12 characters); None = groups by model and
        recording only.
    """
    keys = ["model", "label"] + ([extra] if extra else [])
    backgrounds = list(dict.fromkeys(table["background"]))
    groups = list(dict.fromkeys(zip(*(table[key] for key in keys), strict=True)))
    width = 0.8 / len(backgrounds)
    positions = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(15, 4.8) if extra else (13, 4.4), layout="constrained")
    for k, background in enumerate(backgrounds):
        part = table[table["background"] == background].set_index(keys)
        values = part[column].reindex(groups).to_numpy()
        container = ax.bar(
            positions - 0.4 + width * (k + 0.5),
            values,
            width,
            color=BACKGROUND_COLORS[background],
            label=f"{legend_text} {background}",
        )
        ax.bar_label(container, labels=[value_label(v) for v in values], fontsize=7, padding=2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(
        positions,
        [
            "\n".join([model, LABEL_TEXT[label], *(fill(text, 12) for text in rest)])
            for model, label, *rest in groups
        ],
        fontsize=8 if extra else None,
    )
    low = min(0.0, np.nanmin(table[column]))
    high = max(0.0, np.nanmax(table[column]))
    ax.set_ylim(low - 0.1 * (high - low), high + 0.12 * (high - low))
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
