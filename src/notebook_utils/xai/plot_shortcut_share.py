from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import MODEL_COLORS, SILENCE_BAR_COLOR


def plot_shortcut_share(
    panels: list[tuple[str, pd.DataFrame]],
    models: list[str],
    title: str,
    path: str | Path,
    n_columns: int = 1,
    show_values: bool = True,
) -> None:
    """Mean share of the importance on the shortcut: one group of bars per map, one bar per
    model, a dashed line at the equal share of the panel (its value in the panel title). The
    same y axis 0-100 % everywhere.

    :param panels: (panel title, shortcut_means of one group) pairs.
    :param models: Models in the order of the bars (colours: MODEL_COLORS).
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param n_columns: Panels per row.
    :param show_values: True = the value above every bar (no decimals).
    """
    n_rows = int(np.ceil(len(panels) / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(7.5 * n_columns + 1.5, 3.4 * n_rows + 0.6),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    width = 0.8 / len(models)
    for ax, (panel_title, means) in zip(axes.flat, panels, strict=True):
        positions = np.arange(len(means))
        for k, model in enumerate(models):
            container = ax.bar(
                positions - 0.4 + width * (k + 0.5),
                means[model],
                width,
                color=MODEL_COLORS[model],
                edgecolor="0.3",
                linewidth=0.4,
                label=model,
            )
            if show_values:
                ax.bar_label(container, fmt="%.0f", fontsize=7, padding=1)
        equal_share = means["equal_share"].iloc[0]
        ax.axhline(
            equal_share,
            color=SILENCE_BAR_COLOR,
            linestyle="--",
            linewidth=1.5,
            label="equal share",
        )
        ax.set_xticks(positions, [name.replace(" – ", "\n") for name in means["map"]], fontsize=8)
        ax.set(ylim=(0, 100), xlim=(-0.6, positions[-1] + 0.6))
        ax.set_title(f"{panel_title} – equal share {equal_share:.1f} %", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("share on the shortcut [%]")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
