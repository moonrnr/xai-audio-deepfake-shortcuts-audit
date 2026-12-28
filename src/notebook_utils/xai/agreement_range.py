import numpy as np

from notebook_utils.xai.spearman_maps import spearman_maps


def agreement_range(
    share, size, other=None, n_draws: int = 1000, seed: int = 4
) -> tuple[float, float]:
    """Range of the agreement (Spearman correlation of share and size), or of its difference to
    the agreement of another value, from the recordings drawn again with replacement.

    In every draw the same recordings are used for share and other. Every call starts its own
    generator with the seed, so the result does not depend on the order of the calls.

    :param share: One value per recording, e.g. the share of the maps of one method.
    :param size: The size of the change of the score of the same recordings.
    :param other: None = the range of the agreement itself; otherwise one value per recording
        (e.g. the silence length) and the range of agreement(share) - agreement(other).
    :param n_draws: Number of draws.
    :param seed: Seed of the generator.
    :returns: (low, high) = the 2.5 % and 97.5 % percentiles.
    """
    share, size = np.asarray(share, dtype=float), np.asarray(size, dtype=float)
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(n_draws):
        picked = rng.integers(0, size.size, size.size)
        value = spearman_maps(share[picked], size[picked])
        if other is not None:
            value -= spearman_maps(np.asarray(other, dtype=float)[picked], size[picked])
        results.append(value)
    low, high = np.nanpercentile(results, [2.5, 97.5])
    return float(low), float(high)
