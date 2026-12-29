import time

from main_study_explainer.processing.compute_map import compute_map


def timed_map(job: tuple, context: dict, device: str) -> float:
    """Compute one map and measure its time. The clock starts after the GPU has finished the work
    before it and stops after the GPU has finished the map. The map itself is not kept.

    :param job: (method, map, background or None, steps of IG or None) of config.TIMED_MAPS.
    :param context: recording_context of the recording (with the noise background).
    :param device: "cuda" or "cpu".
    :returns: Seconds of compute_map.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    method, map_name, background, ig_steps = job
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    compute_map(method, map_name, background, {**context, "ig_steps": ig_steps})
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start
