from pathlib import Path

import matplotlib.pyplot as plt

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import DB_RANGE, GREY_CMAP, MAX_HZ, N_STRONGEST
from notebook_utils.xai.draw_cell_boxes import draw_cell_boxes
from notebook_utils.xai.draw_speech_bounds import draw_speech_bounds
from notebook_utils.xai.strongest_cells import strongest_cells


def plot_strongest_cells(
    spectrogram: dict,
    rows: list[dict],
    title: str,
    path: str | Path,
    n: int = N_STRONGEST,
    bound_times: dict | None = None,
    panel_width: float = 6.0,
) -> None:
    """Grey spectrogram of the model input in every panel with a box around the n strongest
    cells of the map of that panel (red = plus, blue = minus).

    :param spectrogram: spectrogram_db of the model input.
    :param rows: figure_rows (one panel per map, with its title).
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param n: Number of boxes per panel.
    :param bound_times: speech_bound_times, or None for no lines (SONICS).
    :param panel_width: Width of one column in inches.
    """
    n_columns = len(rows[0]["maps"])
    fig, axes = plt.subplots(
        len(rows),
        n_columns,
        figsize=(panel_width * n_columns + 1.5, 2.2 * len(rows) + 0.6),
        squeeze=False,
        layout="constrained",
    )
    x_end = spectrogram["s_edges"][-1]
    for row, row_axes in zip(rows, axes, strict=True):
        for ax, one_map, map_title in zip(row_axes, row["maps"], row["titles"], strict=True):
            mesh = ax.pcolormesh(
                spectrogram["s_edges"],
                spectrogram["hz_edges"],
                spectrogram["values"],
                cmap=GREY_CMAP,
                vmin=-DB_RANGE,
                vmax=0,
                rasterized=True,
            )
            cells = strongest_cells(one_map["values"], n)
            draw_cell_boxes(ax, cells, one_map["hz_edges"], one_map["s_edges"])
            if bound_times is not None:
                draw_speech_bounds(ax, bound_times, "black")
            ax.set(xlim=(0, x_end), ylim=(0, MAX_HZ))
            ax.set_title(map_title, fontsize=10)
    fig.colorbar(mesh, ax=axes, label="level [dB]", pad=0.01, shrink=0.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("frequency [Hz]")
    for ax in axes[-1]:
        ax.set_xlabel("time in the model input [s]")
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
