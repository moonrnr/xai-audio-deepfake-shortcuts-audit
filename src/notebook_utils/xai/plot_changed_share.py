from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import LABEL_TEXT, SAMPLE_COLORS


def plot_changed_share(
    speech: pd.DataFrame, songs: pd.DataFrame, title: str, path: str | Path
) -> None:
    """Share of recordings whose decision changed, all recordings next to the drawn ones: speech
    and songs in two panels with the same y axis (0-100 %), the value above every bar (one decimal
    below 1 %).

    :param speech: changed_share_table with group "label".
    :param songs: changed_share_table with group "run".
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    parts = [speech, songs]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 4.6),
        width_ratios=[len(part) for part in parts],
        sharey=True,
        layout="constrained",
    )
    for ax, part, panel in zip(
        axes, parts, ["speech: trim_both, original mode", "songs (all fake)"], strict=True
    ):
        group = part.columns[1]
        positions = np.arange(len(part))
        for k, which in enumerate(["all", "drawn"]):
            values = part[f"share_{which}"].to_numpy()
            container = ax.bar(
                positions - 0.2 + 0.4 * k,
                values,
                0.4,
                color=SAMPLE_COLORS[which],
                label=f"{which} recordings",
            )
            ax.bar_label(
                container,
                labels=[f"{v:.1f}" if 0 < v < 1 else f"{v:.0f}" for v in values],
                fontsize=8,
                padding=2,
            )
        names = [LABEL_TEXT.get(value, value) for value in part[group]]
        ax.set_xticks(
            positions,
            [f"{m}\n{n}" for m, n in zip(part["model"], names, strict=True)],
            fontsize=8,
        )
        ax.set(title=panel, ylim=(0, 105))
    axes[0].set_ylabel("decision changed [%]")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
