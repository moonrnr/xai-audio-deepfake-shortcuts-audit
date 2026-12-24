from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import GRAD_CAM_COLOR, OLD_RULE_COLOR, RAW_COLOR


def plot_rules(
    panels: list[tuple[str, dict, str]], title: str, path: str | Path, n_columns: int = 2
) -> None:
    """Old and new grid rule on top of each other, one panel per model and axis, each panel with
    its own y axis: the raw result (thin light line), the old rule (dashed) and the new rule
    (solid), as steps along time or frequency. A map with time and frequency (aasist) is shown
    along the asked axis as the mean over the other axis.

    :param panels: (panel title, grid_rules, "time" or "frequency") for every panel.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param n_columns: Panels per row.
    """
    n_rows = -(-len(panels) // n_columns)
    fig, axes = plt.subplots(
        n_rows, n_columns, figsize=(13.5, 2.4 * n_rows + 0.9), squeeze=False, layout="constrained"
    )
    lines = [
        ("raw result", RAW_COLOR, "-", 1.0),
        ("old rule: value in the middle", OLD_RULE_COLOR, "--", 1.4),
        ("new rule: mean", GRAD_CAM_COLOR, "-", 1.8),
    ]
    for ax, (panel_title, rules, axis) in zip(axes.flat, panels, strict=False):
        other = 1 if axis == "frequency" else 0
        edge_name = "hz_edges" if axis == "frequency" else "s_edges"
        profiles = [
            (rules[edge_name], rules["values"]),
            (rules["grid"][edge_name], rules["old"]),
            (rules["grid"][edge_name], rules["new"]),
        ]
        for (edges, values), (label, color, style, width) in zip(profiles, lines, strict=True):
            ax.stairs(
                np.nanmean(values, axis=other),
                np.asarray(edges, dtype=float),
                color=color,
                linestyle=style,
                linewidth=width,
                label=label,
                baseline=None,
            )
        ax.axhline(0, color="black", linewidth=0.6)
        grid_edges = rules["grid"][edge_name]
        ax.set_xlim(grid_edges[0], grid_edges[-1])
        ax.set_xlabel("frequency [Hz]" if axis == "frequency" else "time in the model input [s]")
        ax.set_ylabel("value")
        ax.set_title(panel_title, fontsize=10)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
