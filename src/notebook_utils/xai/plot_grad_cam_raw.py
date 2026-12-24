from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.colour_limit import colour_limit
from notebook_utils.xai.config import MAX_HZ, NAN_COLOR
from notebook_utils.xai.plot_map import plot_map
from notebook_utils.xai.plot_signed_bars import plot_signed_bars


def plot_grad_cam_raw(
    panels: list[tuple[str, dict]], title: str, path: str | Path, n_columns: int = 2
) -> None:
    """Raw Grad-CAM results exactly as the method returned them, one panel per result, each with
    its own scale. The kind of panel follows from the saved axes:

    - 2-D with "hz_edges" (aasist): cells at their real frequency edges; grey above the layer;
    - 2-D without "hz_edges" (wav2vec): cells, y axis = rows of learned features (not frequencies);
    - 1-D with "s_edges": bars over time;
    - 1-D with "hz_edges": bars over frequency (Hz on the y axis, as next to a spectrogram).

    :param panels: (panel title, read_raw of one Grad-CAM map) for every panel.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param n_columns: Panels per row.
    """
    n_rows = -(-len(panels) // n_columns)
    fig, axes = plt.subplots(
        n_rows, n_columns, figsize=(13.5, 3.0 * n_rows + 0.6), squeeze=False, layout="constrained"
    )
    for ax, (panel_title, raw) in zip(axes.flat, panels, strict=False):
        values = raw["raw"]
        if values.ndim == 2:
            s_edges = raw["s_edges"]
            hz_edges = raw.get("hz_edges", np.arange(values.shape[0] + 1))
            ax.set_facecolor(NAN_COLOR)
            mesh = plot_map(ax, values, hz_edges, s_edges, colour_limit([values]), s_edges[-1])
            fig.colorbar(mesh, ax=ax, label="value per place", extend="both", pad=0.01)
            if "hz_edges" in raw:
                ax.set_ylabel("frequency [Hz]")
            else:
                ax.set_ylim(0, values.shape[0])
                ax.set_ylabel("learned features\n(not frequencies)")
            ax.set_xlabel("time in the model input [s]")
        elif "s_edges" in raw:
            plot_signed_bars(ax, values, raw["s_edges"])
            ax.set(xlim=(0, raw["s_edges"][-1]), xlabel="time in the model input [s]")
            ax.set_ylabel("value")
        else:
            plot_signed_bars(ax, values, raw["hz_edges"], vertical=False)
            ax.set(ylim=(0, MAX_HZ), ylabel="frequency [Hz]", xlabel="value")
        ax.set_title(panel_title, fontsize=10)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
