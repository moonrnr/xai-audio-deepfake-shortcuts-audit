import numpy as np

from notebook_utils.xai.config import COLOUR_PERCENTILE


def colour_limit(maps: list[np.ndarray], percentile: float = COLOUR_PERCENTILE) -> float:
    """Limit of a colour scale centred at 0 shared by several maps (e.g. both backgrounds).

    :param maps: Maps of any shapes; NaN values are ignored.
    :param percentile: Percentile of the absolute values of all maps together.
    :returns: The limit (> 0); 1.0 if every value is 0 or NaN.
    """
    values = np.abs(np.concatenate([np.ravel(values) for values in maps]))
    values = values[~np.isnan(values)]
    limit = float(np.percentile(values, percentile)) if values.size else 0.0
    return limit if limit > 0 else 1.0
