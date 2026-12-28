import numpy as np

from main_study_explainer.config import GRAD_CAM_LAYERS, HOP_LENGTH, N_FFT, SAMPLE_RATE_HZ
from main_study_explainer.grid.coarse_to_grid import coarse_to_grid
from main_study_explainer.methods.feature_ablation_map import feature_ablation_map
from main_study_explainer.methods.grad_cam_edges import grad_cam_edges
from main_study_explainer.methods.grad_cam_map import grad_cam_map
from main_study_explainer.methods.integrated_gradients_map import integrated_gradients_map
from main_study_explainer.methods.occlusion_map import occlusion_map
from main_study_explainer.torch_model.gradient_context import gradient_context


def compute_map(method: str, map_name: str, background: str | None, context: dict) -> dict:
    """Compute one map of one recording with one method.

    :param method: "occlusion", "ig", "grad_cam" or "feature_ablation".
    :param map_name: The method (IG: ig_map_name, e.g. "ig_200"), or for Grad-CAM a key of
        config.GRAD_CAM_LAYERS.
    :param background: "zeros" or "noise" (occlusion, ig, feature_ablation); None for Grad-CAM.
    :param context: Values of the recording (explain_recording): model, model_name, grid,
        inputs, baselines, forward, input_samples, ig_steps.
    :returns: {"map", "hz_edges", "s_edges" (edges of the rows and columns of the map), "raw",
        "axes" (for the .npz file), "delta" (IG, otherwise None)}.
    """
    grid = context["grid"]
    forward, inputs = context["forward"], context["inputs"]
    if method == "occlusion":
        result = occlusion_map(forward, inputs, context["baselines"][background], grid)
        bins = grid["bin_edges"][1] - grid["bin_edges"][0]
        frames = grid["frame_edges"][1] - grid["frame_edges"][0]
        raw_rows, raw_columns = result["raw"].shape
        axes = {
            "hz_start": np.arange(raw_rows) * bins * SAMPLE_RATE_HZ / N_FFT,
            "s_start": np.arange(raw_columns) * frames * HOP_LENGTH / SAMPLE_RATE_HZ,
        }
        return {
            **result,
            "hz_edges": grid["hz_edges"],
            "s_edges": grid["s_edges"],
            "axes": axes,
            "delta": None,
        }
    if method == "ig":
        with gradient_context(context["model_name"]):
            result = integrated_gradients_map(
                forward, inputs, context["baselines"][background], grid, context["ig_steps"]
            )
        n_bins, n_frames = result["raw"].shape
        axes = {
            "bin_hz": np.arange(n_bins) * SAMPLE_RATE_HZ / N_FFT,
            "frame_s": np.arange(n_frames) * HOP_LENGTH / SAMPLE_RATE_HZ,
        }
        return {**result, "hz_edges": grid["hz_edges"], "s_edges": grid["s_edges"], "axes": axes}
    if method == "feature_ablation":
        result = feature_ablation_map(forward, inputs, context["baselines"][background], grid)
        n_bins, n_frames = result["raw"].shape
        axes = {
            "bin_hz": np.arange(n_bins) * SAMPLE_RATE_HZ / N_FFT,
            "frame_s": np.arange(n_frames) * HOP_LENGTH / SAMPLE_RATE_HZ,
        }
        return {
            **result,
            "hz_edges": grid["hz_edges"],
            "s_edges": grid["s_edges"],
            "axes": axes,
            "delta": None,
        }
    layer = context["model"].get_submodule(GRAD_CAM_LAYERS[context["model_name"]][map_name])
    with gradient_context(context["model_name"]):
        raw = grad_cam_map(forward, inputs, layer)
    values, hz_edges, s_edges = grad_cam_edges(
        context["model"], context["model_name"], map_name, raw, context["input_samples"]
    )
    duration = context["input_samples"] / SAMPLE_RATE_HZ
    axes = {
        name: edges
        for name, edges in (("hz_edges", hz_edges), ("s_edges", s_edges))
        if edges is not None
    }
    return {
        "map": coarse_to_grid(values, hz_edges, s_edges, grid),
        "hz_edges": grid["hz_edges"] if hz_edges is not None else [0.0, SAMPLE_RATE_HZ / 2],
        "s_edges": grid["s_edges"] if s_edges is not None else [0.0, duration],
        "raw": raw,
        "axes": axes,
        "delta": None,
    }
