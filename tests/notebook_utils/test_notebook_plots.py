import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from notebook_utils.plots.average_spectrum import average_spectrum  # noqa: E402
from notebook_utils.plots.plot_spectra import plot_spectra  # noqa: E402
from notebook_utils.plots.plot_spectrograms import plot_spectrograms  # noqa: E402

SAMPLE_RATE = 16000
WAVEFORM = (0.1 * np.random.default_rng(0).standard_normal(SAMPLE_RATE)).astype(np.float32)


def test_average_spectrum_stage_2_frames():
    """Frames of 25 ms at 16 kHz: 201 frequencies, 40 Hz apart, up to 8000 Hz."""
    frequencies, power = average_spectrum(WAVEFORM, SAMPLE_RATE)
    assert frequencies.size == power.size == 201
    assert np.allclose(np.diff(frequencies), 40.0)
    assert frequencies[-1] == 8000.0


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_plots_run():
    """Both plot functions draw without error (smoke test, Agg backend)."""
    filtered = {"half": WAVEFORM * 0.5, "copy": WAVEFORM.copy()}
    plot_spectra("spectra", WAVEFORM, filtered, SAMPLE_RATE, 3800.0)
    plot_spectrograms("spectrograms", WAVEFORM, WAVEFORM * 0.5, SAMPLE_RATE, 3800.0)
    plt.close("all")


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_plots_without_line():
    """cutoff_hz None (the default): no cut-off line is drawn."""
    plot_spectra("spectra", WAVEFORM, {"copy": WAVEFORM.copy()}, SAMPLE_RATE)
    assert all(len(ax.lines) == 2 for ax in plt.gcf().axes)  # before + one result, no line
    plot_spectrograms("spectrograms", WAVEFORM, WAVEFORM * 0.5, SAMPLE_RATE)
    assert all(not ax.lines for ax in plt.gcf().axes)
    plt.close("all")
