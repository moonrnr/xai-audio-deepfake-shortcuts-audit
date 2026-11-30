import matplotlib.pyplot as plt
import numpy as np
import scipy.signal

from xai_audio_deepfake_shortcuts_audit.features.config import FRAME_MS, HOP_MS


def plot_spectrograms(
    title: str,
    waveform: np.ndarray,
    samples: np.ndarray,
    sample_rate: int,
    cutoff_hz: float | None = None,
) -> None:
    """Draw the spectrogram before and after one filter side by side, with the same colours
    (frames of the stage 2 bandwidth measurement: FRAME_MS, HOP_MS).

    :param title: Title of the figure.
    :param waveform: Samples before filtering.
    :param samples: Samples after filtering.
    :param sample_rate: Sample rate in Hz.
    :param cutoff_hz: Cut-off of the filter, drawn as a horizontal line; None for no line.
    """
    frame_length = int(FRAME_MS / 1000 * sample_rate)
    hop_length = int(HOP_MS / 1000 * sample_rate)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    images = []
    for ax, data, label in zip(axes, [waveform, samples], ["before", "after"], strict=True):
        frequencies, times, power = scipy.signal.spectrogram(
            data.astype(np.float64),
            fs=sample_rate,
            nperseg=frame_length,
            noverlap=frame_length - hop_length,
        )
        images.append(10 * np.log10(power + 1e-30))
        ax.set(title=label, xlabel="time [s]")
    top = images[0].max()
    for ax, image in zip(axes, images, strict=True):
        mesh = ax.pcolormesh(times, frequencies, image, vmin=top - 100, vmax=top, shading="auto")
        if cutoff_hz is not None:
            ax.axhline(cutoff_hz, color="white", linestyle="--", linewidth=1)
    axes[0].set_ylabel("frequency [Hz]")
    fig.suptitle(title, y=1.02)
    fig.colorbar(mesh, ax=axes, label="level [dB]")
    plt.show()
