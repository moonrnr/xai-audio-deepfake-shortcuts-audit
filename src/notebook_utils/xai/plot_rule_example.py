from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import GRAD_CAM_COLOR, OLD_RULE_COLOR, RAW_COLOR
from notebook_utils.xai.middle_indices import middle_indices


def plot_rule_example(rules: dict, title: str, path: str | Path) -> None:
    """One axis of one raw Grad-CAM result (only frequency or only time) in three panels with
    the same x and y axis: the raw values (those the old rule uses in a stronger colour), the
    grid with the old rule and the grid with the new rule. Thin lines = edges of the grid cells.

    :param rules: grid_rules of a map with only frequency or only time.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    frequency = rules["hz_edges"] is not None
    edges = np.asarray(rules["hz_edges"] if frequency else rules["s_edges"], dtype=float)
    grid_edges = np.asarray(rules["grid"]["hz_edges" if frequency else "s_edges"], dtype=float)
    raw = np.ravel(rules["values"])
    used = np.zeros(raw.size, dtype=bool)
    index = middle_indices(edges, grid_edges)
    used[index[index >= 0]] = True
    n_cells = grid_edges.size - 1
    panels = [
        (
            edges,
            raw,
            np.where(used, OLD_RULE_COLOR, RAW_COLOR),
            f"raw result: {raw.size} values (dark: the {used.sum()} values the old rule uses)",
        ),
        (
            grid_edges,
            np.ravel(rules["old"]),
            OLD_RULE_COLOR,
            f"old rule: value in the middle ({n_cells} cells)",
        ),
        (grid_edges, np.ravel(rules["new"]), GRAD_CAM_COLOR, f"new rule: mean ({n_cells} cells)"),
    ]
    fig, axes = plt.subplots(
        3, 1, figsize=(11, 7.4), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (bar_edges, values, color, panel_title) in zip(axes, panels, strict=True):
        ax.bar(bar_edges[:-1], values, np.diff(bar_edges), align="edge", color=color, linewidth=0)
        for edge in grid_edges:
            ax.axvline(edge, color="0.85", linewidth=0.6, zorder=0)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(panel_title, fontsize=10)
        ax.set_ylabel("value")
    axes[-1].set_xlim(grid_edges[0], grid_edges[-1])
    axes[-1].set_xlabel("frequency [Hz]" if frequency else "time in the model input [s]")
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
