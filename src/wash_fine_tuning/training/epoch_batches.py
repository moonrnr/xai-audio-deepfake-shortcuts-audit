import numpy as np


def epoch_batches(recordings: int, seed: int, epoch: int, batch_size: int) -> list[np.ndarray]:
    """The batches of one epoch: every recording once, in an order that depends only on the seed
    and the epoch (not on the penalty), so runs with and without the penalty get the same
    batches. The last batch is smaller when the recordings do not fill it.

    :param recordings: Number of recordings of the list.
    :param seed: Seed of the run.
    :param epoch: Epoch, from 1.
    :param batch_size: Recordings per batch.
    :returns: One array of row numbers (of the list) per batch.
    """
    order = np.random.default_rng([seed, epoch]).permutation(recordings)
    return [order[start : start + batch_size] for start in range(0, recordings, batch_size)]
