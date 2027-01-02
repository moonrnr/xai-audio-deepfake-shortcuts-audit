from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.report.config import LABEL_COLORS
from notebook_utils.xai.config import LABEL_TEXT


def plot_scores_per_model(
    pairs: pd.DataFrame, panel_titles: dict[str, str], title: str, path: str | Path
) -> None:
    """Score of every recording with silence (x) and without silence (y), one panel per model side
    by side, as plot_scores_with_without: bona fide and spoof in two colours, dashed lines at 0, a
    thin grey diagonal y = x. All panels have the same range on both axes (the range of the scores
    of all models with a margin of 5 %).

    :param pairs: score_pairs of one mode, one or more models.
    :param panel_titles: Model -> title of its panel, in the order of the panels.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    pairs = pairs[pairs["model"].isin(panel_titles)]
    values = pairs[["score_with", "score_without"]].to_numpy()
    low, high = np.nanmin(values), np.nanmax(values)
    margin = 0.05 * (high - low)
    limits = (low - margin, high + margin)
    n = len(panel_titles)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.6), layout="constrained")
    for ax, (model, panel_title) in zip(np.atleast_1d(axes), panel_titles.items(), strict=True):
        part = pairs[pairs["model"] == model]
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
        ax.set(xlim=limits, ylim=limits, aspect="equal", title=panel_title)
        ax.set(xlabel="score with silence", ylabel="score without silence")
        ax.legend(loc="upper left", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
