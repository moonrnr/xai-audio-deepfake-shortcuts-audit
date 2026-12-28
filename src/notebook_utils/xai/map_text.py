from notebook_utils.xai.config import METHOD_TEXT


def map_text(method: str, background: str | None) -> str:
    """Name of a map as in the tables and charts of 16a and 16b.

    :param method: Map name of the explainer, e.g. "feature_ablation", "ig_200", "grad_cam".
    :param background: "zeros" or "noise"; "" or None for Grad-CAM.
    :returns: e.g. "feature ablation – zeros", "IG – noise", "Grad-CAM – frequency".
    """
    return METHOD_TEXT[method] + (f" – {background}" if background else "")
