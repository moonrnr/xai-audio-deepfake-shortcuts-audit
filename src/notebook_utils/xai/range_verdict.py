def range_verdict(low: float, high: float, words: tuple[str, str, str]) -> str:
    """Verdict from a range: the whole range above 0, 0 inside the range, the whole range below 0.

    :param low: Lower end of the range (agreement_range).
    :param high: Upper end of the range.
    :param words: (above, inside, below), e.g. config.VERDICT_WORDS["speech"].
    :returns: One of the three words.
    """
    above, inside, below = words
    if low > 0:
        return above
    if high < 0:
        return below
    return inside
