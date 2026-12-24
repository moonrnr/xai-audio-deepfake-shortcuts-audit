import numpy as np

from notebook_utils.xai.middle_indices import middle_indices


def rule_counts(rules: dict) -> list[dict]:
    """How many raw values each grid rule uses, for every axis of one grid_rules result.

    Old rule: the raw cells that contain the middle of a grid cell (some may be used twice).
    New rule: the raw cells that overlap at least one grid cell that is not empty.

    :param rules: grid_rules.
    :returns: One dict per axis with edges: axis ("frequency" or "time"), raw_values,
        grid_cells, old_rule_uses, old_rule_uses_twice (raw values used by two or more grid
        cells), new_rule_uses.
    """
    counts = []
    for axis, edges, grid_name, other in (
        ("frequency", rules["hz_edges"], "hz_edges", 1),
        ("time", rules["s_edges"], "s_edges", 0),
    ):
        if edges is None:
            continue
        edges = np.asarray(edges, dtype=float)
        grid_edges = np.asarray(rules["grid"][grid_name], dtype=float)
        index = middle_indices(edges, grid_edges)
        used, times = np.unique(index[index >= 0], return_counts=True)
        filled = ~np.isnan(rules["new"]).all(axis=other)
        low = np.maximum(grid_edges[:-1, None], edges[None, :-1])
        high = np.minimum(grid_edges[1:, None], edges[None, 1:])
        touches = ((high - low) > 0) & filled[:, None]
        counts.append(
            {
                "axis": axis,
                "raw_values": edges.size - 1,
                "grid_cells": grid_edges.size - 1,
                "old_rule_uses": used.size,
                "old_rule_uses_twice": int((times > 1).sum()),
                "new_rule_uses": int(touches.any(axis=0).sum()),
            }
        )
    return counts
