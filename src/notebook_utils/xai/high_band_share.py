import numpy as np

from notebook_utils.xai.column_overlap import column_overlap
from notebook_utils.xai.config import SHORTCUT_LOW_HZ
from notebook_utils.xai.importance_shares import importance_shares


def high_band_share(
    values: np.ndarray, s_edges, hz_edges, song_end_s: float, low_hz: float = SHORTCUT_LOW_HZ
) -> float:
    """Share of the importance of a map that lies in the bands from low_hz up, in %.

    Only the time of the song counts: a song shorter than the model input is filled with zeros,
    and the columns after its end are left out (a column only partly inside the song counts with
    this part). Importance = absolute value of a cell; empty cells (NaN) are left out.

    :param values: Map (rows = bands, columns = time steps); one column (only frequency) also
        works.
    :param s_edges: Time edges of the map (columns + 1), the last one = end of the model input.
    :param hz_edges: Frequency edges of the map (rows + 1).
    :param song_end_s: Where the song ends in the model input, in seconds.
    :param low_hz: Lower edge of the lowest band of the shortcut.
    :returns: Share in % (0 if the map has no importance).
    """
    in_song = column_overlap(s_edges, [(0.0, song_end_s)])
    shares = importance_shares(np.asarray(values, dtype=float) * in_song, "frequency")
    return float(shares[np.asarray(hz_edges[:-1]) >= low_hz].sum())
