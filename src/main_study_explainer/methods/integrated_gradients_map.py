from main_study_explainer.config import IG_DEFAULT_STEPS
from main_study_explainer.grid.map_to_grid import map_to_grid


def integrated_gradients_map(
    forward, inputs, baseline, grid: dict, n_steps: int = IG_DEFAULT_STEPS
) -> dict:
    """Integrated Gradients with captum.attr.IntegratedGradients (defaults: 50 steps,
    Gauss-Legendre), from the background to the input.

    Only extra settings: internal_batch_size=1 (one step at a time on the GPU, for the memory of
    the 120 s songs) and n_steps (--ig-steps; 50 = captum's default, the method of the integral
    stays Gauss-Legendre).

    :param forward: Forward function (make_forward).
    :param inputs: STFT tensor (1, 257, frames, 2).
    :param baseline: STFT tensor of the background, or None for zeros (captum's default 0).
    :param grid: Grid of make_grid.
    :param n_steps: Number of steps of the integral.
    :returns: {"map": map_to_grid of the raw result, "raw": real + imaginary part of the
        attribution (257, frames), "delta": convergence delta (sum of the attribution - score
        difference between input and background)}.
    """
    # imported only here: captum is needed only where a model runs
    from captum.attr import IntegratedGradients

    attribution, delta = IntegratedGradients(forward).attribute(
        inputs,
        baselines=baseline,
        n_steps=n_steps,
        internal_batch_size=1,
        return_convergence_delta=True,
    )
    raw = attribution[0].sum(dim=-1).detach().cpu().double().numpy()
    return {"map": map_to_grid(raw, grid), "raw": raw, "delta": float(delta.sum().item())}
