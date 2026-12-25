from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import LABEL_TEXT, STEPS_COLORS
from notebook_utils.xai.value_label import value_label


def plot_steps_error(table: pd.DataFrame, title: str, path: str | Path) -> None:
    """Error of Integrated Gradients with different numbers of steps: one group of bars per map
    (model, recording, background), one bar per number of steps, the value above every bar.

    Speech and SONICS are in two panels with their own y axis, because the errors of SONICS are
    much smaller.

    :param table: accuracy_table of every number of steps with the extra columns steps and
        abs_error (absolute value of error, in points of the score).
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    keys = ["model", "label", "background"]
    steps = sorted(table["steps"].unique())
    sonics = table["model"].str.startswith("sonics")
    parts = [part for part in (table[~sonics], table[sonics]) if len(part)]
    sizes = [len(part.drop_duplicates(keys)) for part in parts]
    fig, axes = plt.subplots(
        1,
        len(parts),
        figsize=(1.45 * sum(sizes) + 2.5, 4.6),
        width_ratios=sizes,
        squeeze=False,
        layout="constrained",
    )
    width = 0.8 / len(steps)
    for ax, part in zip(axes[0], parts, strict=True):
        groups = list(dict.fromkeys(zip(*(part[key] for key in keys), strict=True)))
        positions = np.arange(len(groups))
        for k, n_steps in enumerate(steps):
            values = part[part["steps"] == n_steps].set_index(keys)["abs_error"]
            values = values.reindex(groups).to_numpy()
            container = ax.bar(
                positions - 0.4 + width * (k + 0.5),
                values,
                width,
                color=STEPS_COLORS[n_steps],
                label=f"{n_steps} steps",
            )
            ax.bar_label(
                container,
                labels=[value_label(v) for v in values],
                fontsize=6.5,
                padding=2,
                rotation=90,
            )
        ax.set_xticks(
            positions,
            [f"{model}\n{LABEL_TEXT[label]}\n{background}" for model, label, background in groups],
            fontsize=8,
        )
        ax.set_ylim(0, 1.22 * np.nanmax(part["abs_error"]))
        ax.set_ylabel("error (points of the score)")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
