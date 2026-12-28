from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS
from notebook_utils.xai.importance_shares import importance_shares


def plot_frequency_shares(
    rows: list[dict],
    title: str,
    path: str | Path,
    legend_text: str = "hidden with",
    colors: dict | None = None,
    panel_titles: list[str] | None = None,
) -> None:
    """One panel per model: share of the importance in every frequency band, one bar per
    background next to each other, the same y axis in all panels.

    :param rows: figure_rows (one row per model, one map per background).
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param legend_text: Words before the background in the legend ("hidden with zeros").
    :param colors: Background -> colour of its bars; None = BACKGROUND_COLORS (e.g.
        {"": GRAD_CAM_COLOR} for Grad-CAM, which has no background: key "").
    :param panel_titles: Title of every panel; None = the model of the row.
    """
    colors = BACKGROUND_COLORS if colors is None else colors
    if panel_titles is None:
        panel_titles = [row["model"] for row in rows]
    fig, axes = plt.subplots(
        len(rows), 1, figsize=(10, 2.0 * len(rows) + 0.6), sharey=True, layout="constrained"
    )
    axes = [axes] if len(rows) == 1 else list(axes)
    for ax, row, panel_title in zip(axes, rows, panel_titles, strict=True):
        width = 0.8 / len(row["maps"])
        hz_edges = row["maps"][0]["hz_edges"]
        positions = np.arange(len(hz_edges) - 1)
        for k, (background, one_map) in enumerate(
            zip(row["backgrounds"], row["maps"], strict=True)
        ):
            ax.bar(
                positions - 0.4 + width * (k + 0.5),
                importance_shares(one_map["values"], "frequency"),
                width,
                color=colors[background or ""],
                label=f"{legend_text} {background or ''}".strip(),
            )
        ax.set_xticks(positions, [f"{low:.0f}" for low in hz_edges[:-1]], fontsize=8)
        ax.set(xlim=(-0.6, positions[-1] + 0.6), title=panel_title, ylabel="share [%]")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    axes[-1].set_xlabel("frequency band, lower edge [Hz] (each band 500 Hz)")
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
