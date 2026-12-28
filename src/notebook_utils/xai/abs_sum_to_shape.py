import numpy as np


def abs_sum_to_shape(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Absolute values of a map, added up over the axis where shape has only one cell.

    Makes an occlusion map (16 x 41) comparable with a Grad-CAM map that has only time (1 x 41)
    or only frequency (16 x 1). Absolute values first, then the sum, so plus and minus do not
    cancel out. Empty cells (NaN) count as 0 in a sum.

    :param values: Map of shape (rows, columns).
    :param shape: Shape of the other map, e.g. (1, 41).
    :returns: Array of the given shape (or the absolute values unchanged if the shapes match).
    """
    result = np.abs(np.asarray(values, dtype=float))
    if shape[0] == 1 and result.shape[0] > 1:
        result = np.nansum(result, axis=0, keepdims=True)
    if shape[1] == 1 and result.shape[1] > 1:
        result = np.nansum(result, axis=1, keepdims=True)
    return result
