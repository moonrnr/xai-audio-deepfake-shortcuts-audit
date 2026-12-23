from pathlib import Path

import matplotlib.pyplot as plt

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.colour_limit import colour_limit
from notebook_utils.xai.plot_map import plot_map
from notebook_utils.xai.stft_edges import stft_edges


def plot_raw_and_grid(
    raws: list[dict], rows: list[dict], input_samples: int, title: str, path: str | Path
) -> None:
    """Raw result of a method (one value per bin and frame) next to its map on the common grid,
    one row per background. Left and right have different colour scales (a cell is the sum of
    many raw values).

    :param raws: read_raw of every background ("raw": (257, frames)).
    :param rows: figure_rows with one_column=True (one map per row, the same backgrounds).
    :param input_samples: Length of the model input in samples (edges of the raw result).
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    fig, axes = plt.subplots(
        len(rows), 2, figsize=(13.5, 3.2 * len(rows) + 0.6), squeeze=False, layout="constrained"
    )
    for row_axes, raw, row in zip(axes, raws, rows, strict=True):
        one_map = row["maps"][0]
        x_end = one_map["s_edges"][-1]
        hz_edges, s_edges = stft_edges(*raw["raw"].shape, input_samples)
        panels = [
            (raw["raw"], hz_edges, s_edges, "raw result (one value per place)", "per place"),
            (
                one_map["values"],
                one_map["hz_edges"],
                one_map["s_edges"],
                "map on the grid",
                "per cell",
            ),
        ]
        for ax, (values, hz, s, name, unit) in zip(row_axes, panels, strict=True):
            mesh = plot_map(ax, values, hz, s, colour_limit([values]), x_end)
            ax.set_title(f"{name} – {row['titles'][0]}", fontsize=10)
            fig.colorbar(mesh, ax=ax, label=f"contribution {unit}", extend="both", pad=0.01)
        row_axes[0].set_ylabel("frequency [Hz]")
    for ax in axes[-1]:
        ax.set_xlabel("time in the model input [s]")
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
