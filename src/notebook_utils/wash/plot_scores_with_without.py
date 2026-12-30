from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.report.config import LABEL_COLORS
from notebook_utils.xai.config import LABEL_TEXT


def plot_scores_with_without(
    pairs: pd.DataFrame, title: str, path: str | Path, limits: tuple[float, float] | None = None
) -> None:
    """Score of every recording with silence (x) and without silence (y), one panel per mode,
    bona fide and spoof in two colours, dashed lines at 0, a thin grey diagonal y = x. Both axes
    and both panels have the same range.

    :param pairs: score_pairs of one model.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param limits: (low, high) of both axes, e.g. the same for several figures; None = the range
        of the scores with a margin of 5 %.
    """
    if limits is None:
        values = pairs[["score_with", "score_without"]].to_numpy()
        low, high = np.nanmin(values), np.nanmax(values)
        margin = 0.05 * (high - low)
        limits = (low - margin, high + margin)
    modes = list(dict.fromkeys(pairs["mode"]))
    fig, axes = plt.subplots(1, len(modes), figsize=(6.2 * len(modes), 5.8), layout="constrained")
    for ax, mode in zip(np.atleast_1d(axes), modes, strict=True):
        part = pairs[pairs["mode"] == mode]
        ax.plot(limits, limits, color="0.6", linewidth=0.8, label="y = x")
        for label, color in LABEL_COLORS.items():
            rows = part[part["label"] == label]
            ax.scatter(
                rows["score_with"],
                rows["score_without"],
                s=14,
                alpha=0.7,
                color=color,
                label=f"{LABEL_TEXT[label]} ({len(rows)})",
            )
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set(xlim=limits, ylim=limits, aspect="equal", title=f"mode {mode}")
        ax.set(xlabel="score with silence", ylabel="score without silence")
        ax.legend(loc="upper left", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
