from main_study_explainer.grid.map_to_grid import map_to_grid


def integrated_gradients_map(forward, inputs, baseline, grid: dict) -> dict:
    """Integrated Gradients with captum.attr.IntegratedGradients (defaults: 50 steps,
    Gauss-Legendre), from the background to the input.

    Only extra setting: internal_batch_size=1 (one step at a time on the GPU, for the memory of
    the 120 s songs).

    :param forward: Forward function (make_forward).
    :param inputs: STFT tensor (1, 257, frames, 2).
    :param baseline: STFT tensor of the background, or None for zeros (captum's default 0).
    :param grid: Grid of make_grid.
    :returns: {"map": map_to_grid of the raw result, "raw": real + imaginary part of the
        attribution (257, frames), "delta": convergence delta (sum of the attribution - score
        difference between input and background)}.
    """
    # imported only here: captum is needed only where a model runs
    from captum.attr import IntegratedGradients

    attribution, delta = IntegratedGradients(forward).attribute(
        inputs, baselines=baseline, internal_batch_size=1, return_convergence_delta=True
    )
    raw = attribution[0].sum(dim=-1).detach().cpu().double().numpy()
    return {"map": map_to_grid(raw, grid), "raw": raw, "delta": float(delta.sum().item())}
