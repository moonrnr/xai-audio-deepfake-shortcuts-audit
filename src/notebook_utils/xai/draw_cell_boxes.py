import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from notebook_utils.xai.config import BOX_COLORS


def draw_cell_boxes(ax: Axes, cells: pd.DataFrame, hz_edges, s_edges, linewidth=1.5) -> None:
    """A box around every cell: red = plus value, blue = minus value.

    The boxes are not clipped by the axes and are drawn above the axis lines, so a box in the
    lowest band (0-500 Hz) or at the edge of the time axis stays fully visible.

    :param ax: Axes to draw on.
    :param cells: strongest_cells (row, column, value).
    :param hz_edges: Band edges of the map (rows + 1).
    :param s_edges: Time edges of the map (columns + 1).
    :param linewidth: Width of the box lines.
    """
    for cell in cells.itertuples():
        low, high = hz_edges[cell.row], hz_edges[cell.row + 1]
        start, end = s_edges[cell.column], s_edges[cell.column + 1]
        color = BOX_COLORS["plus"] if cell.value > 0 else BOX_COLORS["minus"]
        box = Rectangle(
            (start, low),
            end - start,
            high - low,
            fill=False,
            edgecolor=color,
            linewidth=linewidth,
            zorder=3,
            clip_on=False,
        )
        ax.add_patch(box)
