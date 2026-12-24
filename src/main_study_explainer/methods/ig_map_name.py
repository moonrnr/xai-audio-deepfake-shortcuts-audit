from main_study_explainer.config import IG_DEFAULT_STEPS


def ig_map_name(n_steps: int) -> str:
    """Map name of Integrated Gradients with n_steps steps.

    With the default number of steps the name is "ig", as in the pilot run; any other number gets
    its own name, so its maps, raw files and log rows never replace or skip the maps of "ig".

    :param n_steps: Number of steps (--ig-steps).
    :returns: "ig" for IG_DEFAULT_STEPS (50), otherwise e.g. "ig_200".
    """
    return "ig" if n_steps == IG_DEFAULT_STEPS else f"ig_{n_steps}"
