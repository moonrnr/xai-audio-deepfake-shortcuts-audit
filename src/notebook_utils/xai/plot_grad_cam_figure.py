from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import DB_RANGE, MAX_HZ, SPECTROGRAM_CMAP
from notebook_utils.xai.draw_speech_bounds import draw_speech_bounds
from notebook_utils.xai.plot_map import plot_map
from notebook_utils.xai.plot_signed_bars import plot_signed_bars


def plot_grad_cam_figure(
    spectrogram: dict,
    rows: list[dict],
    title: str,
    colorbar_label: str,
    path: str | Path,
    bound_times: dict | None = None,
    frequency_row: dict | None = None,
) -> None:
    """Grad-CAM maps of one recording on the common grid, below the unchanged recording.

    One column with the same time axis: the spectrogram, then one panel per row: coloured cells
    if the map has time and frequency (aasist), bars over time if it has only time (red up,
    blue down). With frequency_row (SONICS) the frequency bars stand to the right of the
    spectrogram, with the same frequency axis. Colour bars sit outside the panels, so all time
    axes have the same width. Every map has its own scale.

    :param spectrogram: spectrogram_db of the model input.
    :param rows: figure_rows of the maps with time (one map per row, no background).
    :param title: Title of the figure (one short line).
    :param colorbar_label: Label of the colour bar of a map with cells.
    :param path: Path of the PNG file.
    :param bound_times: speech_bound_times, or None for no lines (SONICS).
    :param frequency_row: figure_rows entry of the map with only frequency, or None.
    """
    heights = [2.2] + [2.2 if row["maps"][0]["values"].shape[0] > 1 else 1.4 for row in rows]
    width_ratios = [5, 1] if frequency_row else [1]
    fig_height = sum(heights) + 1.2
    fig = plt.figure(figsize=(12.5 if frequency_row else 11, fig_height))
    grid = fig.add_gridspec(
        len(heights),
        len(width_ratios),
        height_ratios=heights,
        width_ratios=width_ratios,
        left=0.08,
        right=0.86,
        top=1 - 0.75 / fig_height,
        bottom=0.55 / fig_height,
        hspace=0.55,
        wspace=0.08,
    )
    top = fig.add_subplot(grid[0, 0])
    x_end = spectrogram["s_edges"][-1]
    mesh = top.pcolormesh(
        spectrogram["s_edges"],
        spectrogram["hz_edges"],
        spectrogram["values"],
        cmap=SPECTROGRAM_CMAP,
        vmin=-DB_RANGE,
        vmax=0,
        rasterized=True,
    )
    top.set(xlim=(0, x_end), ylim=(0, MAX_HZ), title="unchanged recording", ylabel="frequency [Hz]")
    if bound_times is not None:
        draw_speech_bounds(top, bound_times, "white")
    colorbar_parent = top
    if frequency_row:
        side = fig.add_subplot(grid[0, 1], sharey=top)
        one_map = frequency_row["maps"][0]
        plot_signed_bars(side, one_map["values"], one_map["hz_edges"], vertical=False)
        side.set_title(f"{frequency_row['model']} – frequency", fontsize=10)
        side.set_xlabel("value")
        side.xaxis.set_major_locator(MaxNLocator(3))
        side.tick_params(labelleft=False)
        colorbar_parent = side
    fig.colorbar(mesh, cax=colorbar_parent.inset_axes([1.04, 0, 0.03, 1]), label="level [dB]")
    for k, row in enumerate(rows, start=1):
        ax = fig.add_subplot(grid[k, 0], sharex=top)
        one_map = row["maps"][0]
        if one_map["values"].shape[0] > 1:
            cells = plot_map(
                ax, one_map["values"], one_map["hz_edges"], one_map["s_edges"], row["limit"], x_end
            )
            cax = ax.inset_axes([1.01, 0, 0.012, 1])
            fig.colorbar(cells, cax=cax, label=colorbar_label, extend="both")
            ax.set_ylabel("frequency [Hz]")
        else:
            plot_signed_bars(ax, one_map["values"], one_map["s_edges"])
            ax.set_ylabel("value")
        if bound_times is not None:
            draw_speech_bounds(ax, bound_times, "black")
        suffix = " – time" if frequency_row else ""
        ax.set_title(row["titles"][0] + suffix, fontsize=10)
        ax.set_xlim(0, x_end)
    ax.set_xlabel("time in the model input [s]")
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
