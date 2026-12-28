from main_study_explainer.config import GRAD_CAM_LAYERS
from main_study_explainer.methods.ig_map_name import ig_map_name


def map_jobs(
    methods: list[str], backgrounds: list[str], model_name: str, ig_steps: int
) -> list[tuple]:
    """All maps of one recording: every method other than Grad-CAM once per background,
    Grad-CAM once (no background; SONICS: two maps).

    :param methods: e.g. ["occlusion", "ig", "grad_cam"] (args.methods).
    :param backgrounds: e.g. ["zeros", "noise"] (args.backgrounds).
    :param model_name: Key of config.MODELS.
    :param ig_steps: Number of steps of Integrated Gradients (--ig-steps): the map name of
        "ig" is ig_map_name(ig_steps).
    :returns: List of (method, map name, background or None), e.g. ("ig", "ig", "zeros"),
        ("ig", "ig_200", "noise"), ("grad_cam", "grad_cam_time", None).
    """
    jobs = []
    for method in methods:
        if method == "grad_cam":
            jobs += [(method, name, None) for name in GRAD_CAM_LAYERS[model_name]]
        else:
            name = ig_map_name(ig_steps) if method == "ig" else method
            jobs += [(method, name, background) for background in backgrounds]
    return jobs
