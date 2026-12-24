from pathlib import Path

import matplotlib.pyplot as plt

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import DB_RANGE, FIGURE_DPI, MAX_HZ, SPECTROGRAM_CMAP
from notebook_utils.xai.draw_speech_bounds import draw_speech_bounds
from notebook_utils.xai.plot_map import plot_map


def plot_xai_figure(
    spectrogram: dict,
    rows: list[dict],
    title: str,
    colorbar_label: str,
    path: str | Path,
    bound_times: dict | None = None,
    panel_width: float = 6.0,
    show: bool = True,
    colorbar_per_map: bool = False,
) -> None:
    """Draw the spectrogram of the model input above every column and the maps below it, and
    save the figure.

    All panels have the same axes: time of the model input (0 to its end) and 0-MAX_HZ. Each
    map row has its own colour bar (its limit), with arrows for values beyond the limit.
    With colorbar_per_map=True every map has its own colour bar instead; a row with "limits"
    (one per map) then gives every map its own limit (e.g. Grad-CAM next to a random map).

    :param spectrogram: spectrogram_db of the model input.
    :param rows: figure_rows (the same number of maps in every row = number of columns).
    :param title: Title of the figure (one short line; the descriptions are in the notebook).
    :param colorbar_label: Label of the colour bars of the maps.
    :param path: Path of the PNG file.
    :param bound_times: speech_bound_times, or None for no lines (SONICS).
    :param panel_width: Width of one column in inches.
    :param show: True = save and show in the notebook (save_figure); False = only save, at the
        same resolution (e.g. a large version that is not shown).
    :param colorbar_per_map: True = one colour bar per map (row["limits"] or row["limit"]).
    """
    n_columns = len(rows[0]["maps"])
    fig, axes = plt.subplots(
        1 + len(rows),
        n_columns,
        figsize=(panel_width * n_columns + 1.5, 2.2 * (1 + len(rows)) + 0.8),
        squeeze=False,
        layout="constrained",
    )
    x_end = spectrogram["s_edges"][-1]
    for ax in axes[0]:
        mesh = ax.pcolormesh(
            spectrogram["s_edges"],
            spectrogram["hz_edges"],
            spectrogram["values"],
            cmap=SPECTROGRAM_CMAP,
            vmin=-DB_RANGE,
            vmax=0,
            rasterized=True,
        )
        ax.set(xlim=(0, x_end), ylim=(0, MAX_HZ), title="unchanged recording")
        if bound_times is not None:
            draw_speech_bounds(ax, bound_times, "white")
    fig.colorbar(mesh, ax=axes[0, :], label="level [dB]", pad=0.01)
    for row, row_axes in zip(rows, axes[1:], strict=True):
        limits = row["limits"] if "limits" in row else [row["limit"]] * len(row["maps"])
        for ax, one_map, map_title, limit in zip(
            row_axes, row["maps"], row["titles"], limits, strict=True
        ):
            mesh = plot_map(
                ax, one_map["values"], one_map["hz_edges"], one_map["s_edges"], limit, x_end
            )
            ax.set_title(map_title, fontsize=10)
            if bound_times is not None:
                draw_speech_bounds(ax, bound_times, "black")
            if colorbar_per_map:
                fig.colorbar(mesh, ax=ax, label=colorbar_label, extend="both", pad=0.01)
        if not colorbar_per_map:
            fig.colorbar(mesh, ax=row_axes, label=colorbar_label, extend="both", pad=0.01)
    for ax in axes[:, 0]:
        ax.set_ylabel("frequency [Hz]")
    for ax in axes[-1]:
        ax.set_xlabel("time in the model input [s]")
    fig.suptitle(title, fontsize=12)
    if show:
        save_figure(fig, path)
    else:
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
