from pathlib import Path

import matplotlib.pyplot as plt

from notebook_utils.plots.save_figure import save_figure
from notebook_utils.xai.config import DB_RANGE, MAX_HZ, SPECTROGRAM_CMAP


def plot_ig_path(example: dict, title: str, path: str | Path) -> None:
    """Figure "how IG works": one row per background, one column per point of the way, the
    score under the panels where it is known (0 % and 100 %).

    :param example: ig_path_example.
    :param title: Title of the figure (one short line).
    :param path: Path of the PNG file.
    """
    shares, backgrounds = example["shares"], example["backgrounds"]
    fig, axes = plt.subplots(
        len(backgrounds),
        len(shares),
        figsize=(4.2 * len(shares) + 1, 3.3 * len(backgrounds)),
        squeeze=False,
        layout="constrained",
    )
    for row, background in enumerate(backgrounds):
        for column, share in enumerate(shares):
            ax = axes[row, column]
            spectrogram = example["spectrograms"][background][column]
            mesh = ax.pcolormesh(
                spectrogram["s_edges"],
                spectrogram["hz_edges"],
                spectrogram["values"],
                cmap=SPECTROGRAM_CMAP,
                vmin=-DB_RANGE,
                vmax=0,
                rasterized=True,
            )
            ax.set(xlim=(0, spectrogram["s_edges"][-1]), ylim=(0, MAX_HZ))
            ax.set_title(f"{share:.0%} of the way – background: {background}", fontsize=10)
            score = example["scores"][background][column]
            text = "time in the model input [s]"
            ax.set_xlabel(text if score is None else f"{text}\nscore {score:.2f}")
        axes[row, 0].set_ylabel("frequency [Hz]")
    fig.colorbar(mesh, ax=axes, label="level [dB] (0 = loudest of the recording)", pad=0.01)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, path)
