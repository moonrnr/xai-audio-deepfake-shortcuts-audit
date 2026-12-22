import numpy as np


def occlusion_map(forward, inputs, baseline, grid: dict) -> dict:
    """Occlusion with captum.attr.Occlusion (defaults, except the window and the background).

    The window is one grid cell, (bins per cell, frames per cell, 2), and the strides are the
    same, so the windows do not overlap and every value of a window is the same number: score
    of the input - score with this window replaced by the background.

    Known, very small difference to the grid: captum steps the window from the start, so the
    Nyquist bin (256) is a window of its own (extra row), and for SONICS the frame after the last
    full step (5 s: frame 500, 120 s: frame 12000) is one too (extra column). These are dropped:
    the last band of the map covers bins 240-255 (not 256), the last SONICS column its first
    full step.

    :param forward: Forward function (make_forward).
    :param inputs: STFT tensor (1, 257, frames, 2) (stft_tensor).
    :param baseline: STFT tensor of the background, or None for zeros (captum's default 0).
    :param grid: Grid of make_grid.
    :returns: {"map": (rows, columns), "raw": one value per window (rows + 1, columns or
        columns + 1)}.
    """
    # imported only here: captum is needed only where a model runs
    from captum.attr import Occlusion

    bins = grid["bin_edges"][1] - grid["bin_edges"][0]
    frames = grid["frame_edges"][1] - grid["frame_edges"][0]
    window = (bins, frames, 2)
    attribution = Occlusion(forward).attribute(
        inputs, sliding_window_shapes=window, strides=window, baselines=baseline
    )
    # the value at the first bin and frame of every window
    raw = attribution[0, ::bins, ::frames, 0].detach().cpu().numpy().astype(np.float64)
    rows, columns = len(grid["bin_edges"]) - 1, len(grid["frame_edges"]) - 1
    return {"map": raw[:rows, :columns], "raw": raw}
