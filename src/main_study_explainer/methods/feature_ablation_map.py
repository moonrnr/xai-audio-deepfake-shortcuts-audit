import numpy as np

from main_study_explainer.grid.cell_mask import cell_mask


def feature_ablation_map(forward, inputs, baseline, grid: dict) -> dict:
    """Feature ablation with captum.attr.FeatureAblation (defaults, except the mask and the
    background).

    The mask (cell_mask) gives every bin and frame the number of its grid cell, the same for the
    real and the imaginary part, so one cell is replaced by the background at a time and every
    value of a cell is the same number: score of the input - score with this cell replaced. Unlike
    occlusion_map nothing is dropped: the Nyquist bin belongs to the last band and the last
    SONICS frame to the last column.

    :param forward: Forward function (make_forward).
    :param inputs: STFT tensor (1, 257, frames, 2) (stft_tensor).
    :param baseline: STFT tensor of the background, or None for zeros (captum's default 0).
    :param grid: Grid of make_grid.
    :returns: {"map": (rows, columns), "raw": the attribution of the real part (257, frames),
        as captum gives it (the imaginary part has the same values)}.
    """
    # imported only here: torch and captum are needed only where a model runs
    import torch
    from captum.attr import FeatureAblation

    mask = torch.as_tensor(cell_mask(grid), device=inputs.device)
    mask = mask[None, :, :, None].expand_as(inputs)
    attribution = FeatureAblation(forward).attribute(inputs, baselines=baseline, feature_mask=mask)
    raw = attribution[0, :, :, 0].detach().cpu().numpy().astype(np.float64)
    # the value at the first bin and frame of every cell
    first_bins, first_frames = grid["bin_edges"][:-1], grid["frame_edges"][:-1]
    return {"map": raw[np.ix_(first_bins, first_frames)], "raw": raw}
