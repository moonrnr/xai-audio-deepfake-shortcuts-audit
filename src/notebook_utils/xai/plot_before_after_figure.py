from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import (
    DB_RANGE,
    MAX_HZ,
    NO_DATA_STYLE,
    NO_DATA_TEXT,
    SPECTROGRAM_CMAP,
)
from notebook_utils.xai.draw_speech_bounds import draw_speech_bounds
from notebook_utils.xai.plot_map import plot_map
from notebook_utils.xai.plot_signed_bars import plot_signed_bars


def plot_before_after_figure(
    spectrograms: list[dict],
    rows: list[dict],
    line_times: list[dict],
    column_titles: list[str],
    title: str,
    path: str | Path,
    dpi: int = 200,
    time_end: float | None = None,
    no_data: list[tuple[float, float] | None] | None = None,
) -> None:
    """Draw one case before (left) and after (right) the modification and save the figure.

    Top row: the spectrogram of each model input (its own, on one dB scale). Below: one row per
    map. Cells (time and frequency) use the limit of the row; all rows with the same colour bar
    label and cells share one colour bar with arrows. A map with only time or only frequency is
    drawn as bars (red = plus, blue = minus), with the same value axis left and right and no
    colour bar. Dashed, dotted and dash-dotted lines (line_times) on every panel with a time
    axis. Every column has its own time axis, from 0 to the end of its spectrogram, or both have
    the same axis to time_end. no_data: the part of the time axis of a column without data, drawn
    with diagonal lines (NO_DATA_STYLE) in every panel with a time axis, and one legend below.

    :param spectrograms: before_after_spectrograms (one per column).
    :param rows: before_after_rows.
    :param line_times: before_after_line_times (one per column).
    :param column_titles: e.g. ["before", "after: silence removed"].
    :param title: Title of the figure (case_title).
    :param path: Path of the PNG file.
    :param dpi: Resolution of the PNG file.
    :param time_end: End of the time axis of both columns; None = the end of each spectrogram.
    :param no_data: (start, end) in seconds or None, one per column; None = nothing.
    """
    fig, axes = plt.subplots(
        1 + len(rows), 2, figsize=(13.5, 2.2 * (1 + len(rows)) + 1.0), layout="constrained"
    )
    x_ends = [time_end or spectrogram["s_edges"][-1] for spectrogram in spectrograms]
    no_data = no_data or [None, None]
    for ax, spectrogram, times, column_title, x_end in zip(
        axes[0], spectrograms, line_times, column_titles, x_ends, strict=True
    ):
        mesh = ax.pcolormesh(
            spectrogram["s_edges"],
            spectrogram["hz_edges"],
            spectrogram["values"],
            cmap=SPECTROGRAM_CMAP,
            vmin=-DB_RANGE,
            vmax=0,
            rasterized=True,
        )
        ax.set(xlim=(0, x_end), ylim=(0, MAX_HZ))
        ax.set_title(f"{column_title}\nspectrogram of the model input", fontsize=10)
        draw_speech_bounds(ax, times, "white")
    fig.colorbar(mesh, ax=axes[0, :], label="level [dB]", pad=0.01)
    colour_bars = {}
    for row, row_axes in zip(rows, axes[1:], strict=True):
        largest = np.nanmax([np.nanmax(np.abs(one_map["values"])) for one_map in row["maps"]])
        axis_end = 1.05 * largest if largest > 0 else 1.0
        for ax, one_map, times, x_end in zip(
            row_axes, row["maps"], line_times, x_ends, strict=True
        ):
            values = one_map["values"]
            if row["kind"] == "cells":
                cells = plot_map(
                    ax, values, one_map["hz_edges"], one_map["s_edges"], row["limit"], x_end
                )
            elif row["kind"] == "time bars":
                plot_signed_bars(ax, values, one_map["s_edges"])
                ax.set(xlim=(0, x_end), ylim=(-axis_end, axis_end))
            else:
                plot_signed_bars(ax, values, one_map["hz_edges"], vertical=False)
                ax.set(xlim=(-axis_end, axis_end), ylim=(0, MAX_HZ))
            if row["kind"] != "frequency bars":
                draw_speech_bounds(ax, times, "black")
            ax.set_title(row["title"], fontsize=10)
        if row["kind"] == "cells":
            colour_bars.setdefault(row["colorbar_label"], (cells, []))[1].extend(row_axes)
        axes_label = "value" if row["kind"] == "time bars" else "frequency [Hz]"
        row_axes[0].set_ylabel(axes_label)
        if row["kind"] == "frequency bars":
            for ax in row_axes:
                ax.set_xlabel("value")
    for label, (cells, colour_bar_axes) in colour_bars.items():
        fig.colorbar(cells, ax=colour_bar_axes, label=label, extend="both", pad=0.01)
    axes[0, 0].set_ylabel("frequency [Hz]")
    time_rows = [k for k, row in enumerate(rows, start=1) if row["kind"] != "frequency bars"]
    for ax in axes[time_rows[-1]]:
        ax.set_xlabel("time in the model input [s]")
    for column, span in enumerate(no_data):
        if span is not None:
            for k in [0, *time_rows]:
                axes[k, column].axvspan(*span, **NO_DATA_STYLE)
    if any(span is not None for span in no_data):
        handle = Patch(**NO_DATA_STYLE, label=NO_DATA_TEXT)
        fig.legend(handles=[handle], loc="outside lower center", fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path, dpi)
