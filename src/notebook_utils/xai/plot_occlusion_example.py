from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import DB_RANGE, MAX_HZ, SPECTROGRAM_CMAP


def plot_occlusion_example(
    example: dict, title: str, path: str | Path, zoom_s: float = 0.5, zoom_hz: float = 2000.0
) -> None:
    """Figure "how occlusion works": one column per spectrogram (unchanged, then the cell hidden
    with each background), the whole input on top and a zoom on the cell below, the score under
    every column.

    :param example: occlusion_example.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    :param zoom_s: Width of the zoom in seconds (centred on the cell, kept inside the input).
    :param zoom_hz: Height of the zoom in Hz (kept inside 0-MAX_HZ).
    """
    spectrograms = example["spectrograms"]
    (start, end), (low, high) = example["cell"]["s"], example["cell"]["hz"]
    x_end = spectrograms[0]["s_edges"][-1]
    zoom_x0 = min(max((start + end - zoom_s) / 2, 0), x_end - zoom_s)
    zoom_y0 = min(max((low + high - zoom_hz) / 2, 0), MAX_HZ - zoom_hz)
    limits = [
        ((0, x_end), (0, MAX_HZ)),
        ((zoom_x0, zoom_x0 + zoom_s), (zoom_y0, zoom_y0 + zoom_hz)),
    ]
    fig, axes = plt.subplots(
        2, len(spectrograms), figsize=(4.5 * len(spectrograms) + 1, 6.5), layout="constrained"
    )
    for column, spectrogram in enumerate(spectrograms):
        for row, (x_limits, y_limits) in enumerate(limits):
            ax = axes[row, column]
            mesh = ax.pcolormesh(
                spectrogram["s_edges"],
                spectrogram["hz_edges"],
                spectrogram["values"],
                cmap=SPECTROGRAM_CMAP,
                vmin=-DB_RANGE,
                vmax=0,
                rasterized=True,
            )
            box = Rectangle(
                (start, low), end - start, high - low, fill=False, edgecolor="white", linewidth=1.5
            )
            ax.add_patch(box)
            ax.set(xlim=x_limits, ylim=y_limits)
        axes[0, column].set_title(example["titles"][column])
        score = example["scores"][column]
        before = example["scores"][0]
        text = f"score {score:.2f}" if column == 0 else f"score {before:.2f} -> {score:.2f}"
        axes[1, column].set_xlabel(f"time in the model input [s]\n{text}", fontsize=11)
    axes[0, 0].set_ylabel("frequency [Hz]")
    axes[1, 0].set_ylabel("frequency [Hz] (zoom)")
    fig.colorbar(mesh, ax=axes, label="level [dB] (0 = loudest of the original)", pad=0.01)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
