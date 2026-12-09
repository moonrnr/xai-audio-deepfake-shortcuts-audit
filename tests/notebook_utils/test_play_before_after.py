import numpy as np

from notebook_utils.players.play_before_after import play_before_after


def test_play_before_after(capsys):
    """Two players; a peak above full scale is scaled down instead of raising."""
    before = np.full(32000, 0.5, dtype=np.float32)
    after = np.full(32000, 1.5, dtype=np.float32)
    play_before_after(before, after, 16000, 1)
    assert capsys.readouterr().out.count("before") == 1
