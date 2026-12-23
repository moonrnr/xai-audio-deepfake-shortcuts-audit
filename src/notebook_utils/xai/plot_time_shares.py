from pathlib import Path

import matplotlib.pyplot as plt

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import BACKGROUND_COLORS, SILENCE_COLOR
from notebook_utils.xai.importance_shares import importance_shares


def plot_time_shares(
    rows: list[dict],
    title: str,
    path: str | Path,
    bound_times: dict | None = None,
    legend_text: str = "hidden with",
) -> None:
    """One panel per model: share of the importance in every time step, one line per
    background, the same y axis in all panels.

    Speech: the time outside the speech bounds (before the start, after the end, in every copy)
    is light grey.

    :param rows: figure_rows (one row per model, one map per background).
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param bound_times: speech_bound_times, or None for no grey areas (SONICS).
    :param legend_text: Words before the background in the legend ("hidden with zeros").
    """
    fig, axes = plt.subplots(
        len(rows), 1, figsize=(10, 2.0 * len(rows) + 0.6), sharey=True, layout="constrained"
    )
    axes = [axes] if len(rows) == 1 else list(axes)
    for ax, row in zip(axes, rows, strict=True):
        x_end = row["maps"][0]["s_edges"][-1]
        if bound_times is not None:
            ends = bound_times["end"] + [x_end] * (
                len(bound_times["start"]) - len(bound_times["end"])
            )
            gaps = list(zip([0.0] + ends, bound_times["start"] + [x_end], strict=True))
            for k, (gap_start, gap_end) in enumerate(g for g in gaps if g[1] > g[0]):
                label = "silence" if k == 0 else None
                ax.axvspan(gap_start, gap_end, color=SILENCE_COLOR, linewidth=0, label=label)
        for background, one_map in zip(row["backgrounds"], row["maps"], strict=True):
            ax.stairs(
                importance_shares(one_map["values"], "time"),
                one_map["s_edges"],
                color=BACKGROUND_COLORS[background],
                linewidth=1.5,
                label=f"{legend_text} {background}",
            )
        ax.set(xlim=(0, x_end), title=row["model"], ylabel="share [%]")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    axes[-1].set_xlabel("time in the model input [s]")
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
