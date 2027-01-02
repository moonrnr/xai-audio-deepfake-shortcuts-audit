import importlib
from pathlib import Path
from unittest import mock

from matplotlib.figure import Figure


def plot_bar_panels_with_x_label(xlabel: str, *args, **kwargs) -> None:
    """notebook_utils.plots.plot_bar_panels with a label on every x axis. plot_bar_panels (old
    part of the project, not changed) leaves the x axes without a label and saves the figure
    itself, so the label is set just before it saves the figure.

    :param xlabel: Label of every x axis.
    :param args: Arguments of plot_bar_panels.
    :param kwargs: Keyword arguments of plot_bar_panels.
    """
    module = importlib.import_module("notebook_utils.plots.plot_bar_panels")
    save_figure = module.save_figure

    def save_with_x_label(fig: Figure, path: str | Path) -> None:
        for ax in fig.axes:
            if ax.get_visible():
                ax.set_xlabel(xlabel, fontsize=11)
        save_figure(fig, path)

    with mock.patch.object(module, "save_figure", save_with_x_label):
        module.plot_bar_panels(*args, **kwargs)
