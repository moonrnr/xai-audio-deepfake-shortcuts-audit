def valid_mean(shares, empty) -> tuple:
    """Mean of the silence shares of a batch without the maps without importance (empty, share
    0 from map_silence_share); such a recording does not count in the penalty. The same code
    works with numpy arrays and torch tensors (the mean keeps the gradient).

    :param shares: One share per recording, 1-D.
    :param empty: True for a map without importance, the same length.
    :returns: (mean of the other shares, 0 if all maps are empty; number of empty maps).
    """
    valid = ~empty
    count = int(valid.sum())
    return shares[valid].sum() / max(count, 1), len(shares) - count
