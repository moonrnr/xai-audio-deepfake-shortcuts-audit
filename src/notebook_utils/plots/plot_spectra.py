import matplotlib.pyplot as plt
import numpy as np

from notebook_utils.plots.average_spectrum import average_spectrum


def plot_spectra(
    title: str,
    waveform: np.ndarray,
    filtered: dict,
    sample_rate: int,
    cutoff_hz: float | None = None,
) -> None:
    """Draw the average spectrum before and after each filter in one plot.

    :param title: Title of the plot.
    :param waveform: Samples before filtering.
    :param filtered: Design name -> filtered samples.
    :param sample_rate: Sample rate in Hz.
    :param cutoff_hz: Cut-off of the filters, drawn as a vertical line; None for no line.
    """
    frequencies, power_before = average_spectrum(waveform, sample_rate)
    reference = power_before.max()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(
        frequencies,
        10 * np.log10(power_before / reference + 1e-30),
        color="black",
        linewidth=2.5,
        label="before",
    )
    for name, samples in filtered.items():
        _, power = average_spectrum(samples, sample_rate)
        ax.plot(frequencies, 10 * np.log10(power / reference + 1e-30), linewidth=1.2, label=name)
    if cutoff_hz is not None:
        ax.axvline(cutoff_hz, color="grey", linestyle="--", linewidth=1)
    ax.set(
        xlim=(0, sample_rate / 2),
        ylim=(-150, 5),
        title=title,
        xlabel="frequency [Hz]",
        ylabel="level [dB, 0 = strongest frequency before]",
    )
    ax.legend(loc="lower left", fontsize=9)
    plt.show()
