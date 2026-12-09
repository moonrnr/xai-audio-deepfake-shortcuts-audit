import numpy as np


def play_before_after(
    before: np.ndarray, after: np.ndarray, sample_rate: int, seconds: float
) -> None:
    """Show notebook players for the start of a recording before and after a change, at the
    same level (both scaled down together only if a peak is above full scale).

    :param before: Samples before the change.
    :param after: Samples after the change.
    :param sample_rate: Sample rate in Hz.
    :param seconds: Length of the played start in seconds (keeps long songs small).
    """
    # imported only here: IPython is a notebook (dev) dependency, not one of the package
    from IPython.display import Audio, display

    end = int(seconds * sample_rate)
    scale = 1 / max(1.0, np.abs(before).max(), np.abs(after).max())
    for label, data in [("before", before), ("after", after)]:
        print(label)
        display(Audio(data[:end] * scale, rate=sample_rate, normalize=False))
