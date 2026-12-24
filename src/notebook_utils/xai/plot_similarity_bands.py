from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS, CHANCE_COLOR
from notebook_utils.xai.value_label import value_label


def plot_similarity_bands(table: pd.DataFrame, label: str, title: str, path: str | Path) -> None:
    """One panel per model: one group per pair of methods and axis, one bar per background,
    and a light grey band behind every bar: the range of similarity by chance.

    All panels have the same y axis from -1 to 1.

    :param table: methods_similarity_table.
    :param label: Label of the recording to draw, e.g. "bonafide".
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    rows = table[table["label"] == label]
    models = list(dict.fromkeys(rows["model"]))
    backgrounds = list(dict.fromkeys(rows["background"]))
    n_groups = rows.groupby("model")["pair"].size().max() // len(backgrounds)
    n_columns = 2 if len(models) > 1 else 1
    n_rows = int(np.ceil(len(models) / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(max(6.5, 1.35 * n_groups) * n_columns, 3.4 * n_rows + 0.8),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    width = 0.8 / len(backgrounds)
    for ax, model in zip(axes.flat, models, strict=False):
        part = rows[rows["model"] == model]
        groups = list(dict.fromkeys(zip(part["pair"], part["axis"], strict=True)))
        positions = np.arange(len(groups))
        part = part.set_index(["pair", "axis", "background"])
        for k, background in enumerate(backgrounds):
            keys = [(pair, axis, background) for pair, axis in groups]
            one = part.reindex(keys)
            x = positions - 0.4 + width * (k + 0.5)
            ax.bar(
                x,
                one["chance_high"] - one["chance_low"],
                width * 1.15,
                bottom=one["chance_low"],
                color=CHANCE_COLOR,
                zorder=1,
            )
            container = ax.bar(
                x, one["spearman"], width * 0.75, color=BACKGROUND_COLORS[background], zorder=2
            )
            ax.bar_label(
                container,
                labels=[value_label(value) for value in one["spearman"]],
                fontsize=8,
                padding=2,
            )
        ax.axhline(0, color="black", linewidth=0.8, zorder=3)
        ax.set_xticks(
            positions,
            [pair.replace(" – ", " –\n") + f"\n({axis})" for pair, axis in groups],
            fontsize=8,
        )
        ax.set(ylim=(-1.15, 1.15), title=model)
    for ax in axes.flat[len(models) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Spearman (absolute values)")
    handles = [Patch(color=BACKGROUND_COLORS[b], label=f"background: {b}") for b in backgrounds]
    handles.append(Patch(color=CHANCE_COLOR, label="by chance (random maps)"))
    fig.legend(handles=handles, loc="outside right upper", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
