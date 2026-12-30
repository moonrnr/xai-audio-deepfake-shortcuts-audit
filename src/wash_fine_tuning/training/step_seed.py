def step_seed(seed: int, epoch: int, step: int) -> int:
    """Seed of torch before one training step, so that the Dropout of a step depends only on the
    seed, the epoch and the step (the same in runs with and without the penalty, and after a
    restart).

    :param seed: Seed of the run.
    :param epoch: Epoch, from 1.
    :param step: Step of the epoch, from 1.
    :returns: A different non-negative number for every (seed, epoch, step) of a training.
    """
    return (seed * 1_000 + epoch) * 100_000 + step
