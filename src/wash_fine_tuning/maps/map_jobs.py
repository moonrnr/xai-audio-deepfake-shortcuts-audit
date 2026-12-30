from wash_fine_tuning.config import MAP_JOBS


def map_jobs(maps: list[str], backgrounds: list[str]) -> list[tuple]:
    """The maps of one recording: the jobs of config.MAP_JOBS of the chosen methods, IG and
    feature ablation only with the chosen backgrounds (Grad-CAM has none).

    :param maps: Methods in the order of config.METHODS.
    :param backgrounds: Backgrounds in the order of config.BACKGROUNDS.
    :returns: (method, map name, background) of every map.
    """
    return [
        job
        for method in maps
        for job in MAP_JOBS[method]
        if job[2] is None or job[2] in backgrounds
    ]
