import numpy as np

from notebook_utils.xai.column_overlap import column_overlap
from notebook_utils.xai.importance_shares import importance_shares


def silence_share(values: np.ndarray, s_edges, speech: list[tuple[float, float]]) -> float:
    """Share of the importance of a map that lies in the silence, in %.

    Importance = absolute value of a cell; empty cells (NaN) are left out (importance_shares).
    Silence = the time outside the speech (before the start and after the end of every copy);
    pauses inside the speech are not silence. A column that is only partly silent counts only
    with its silent part.

    :param values: Map (rows = bands, columns = time steps); one row (only time) also works.
    :param s_edges: Time edges of the map (columns + 1), the last one = end of the model input.
    :param speech: speech_intervals of the recording.
    :returns: Share in % (0 if the map has no importance).
    """
    silent = 1 - column_overlap(s_edges, speech)
    return float((silent * importance_shares(values, "time")).sum())
