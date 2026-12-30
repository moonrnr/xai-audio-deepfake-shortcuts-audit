from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.report.config import LABEL_COLORS
from notebook_utils.xai.config import LABEL_TEXT


def plot_share_against_equal(mass: pd.DataFrame, title: str, path: str | Path) -> None:
    """Silence share of the map of every recording against its equal share: one point per
    recording, bona fide and spoof in two colours, a thin grey line where both are equal. A point
    below the line has less importance on the silence than a map with the same importance
    everywhere. Both axes go from 0 to 100 %.

    :param mass: mass_table (columns label, mass_pct, equal_share_pct), one model.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    fig, ax = plt.subplots(figsize=(6.4, 6.0), layout="constrained")
    ax.plot([0, 100], [0, 100], color="0.6", linewidth=0.8, label="silence share = equal share")
    for label, color in LABEL_COLORS.items():
        rows = mass[mass["label"] == label]
        if rows.empty:
            continue
        ax.scatter(
            rows["equal_share_pct"],
            rows["mass_pct"],
            s=14,
            alpha=0.7,
            color=color,
            label=f"{LABEL_TEXT[label]} ({len(rows)})",
        )
    ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
    ax.set(xlabel="equal share [%]", ylabel="silence share of the map [%]")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
