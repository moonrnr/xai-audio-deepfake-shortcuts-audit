from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from notebook_utils.plots.save_figure import save_figure


def plot_outcome_per_label(
    counts: pd.DataFrame,
    labels: dict[str, tuple[str, list[str]]],
    models: list[str],
    dataset_text: dict[str, str],
    colors: dict[str, str],
    title: str,
    path: str | Path,
    min_text: int = 6,
) -> None:
    """Draw one row of panels per label and one panel per model, with one stacked bar of the
    decision outcomes per dataset, and save it.

    :param counts: Table of outcome_counts with the columns label, model, dataset and one column
        per outcome (numbers of recordings); rows of other datasets (e.g. the sums) are not drawn.
    :param labels: Label -> (text of the label, what the model said before -> after for every
        outcome, in the order of colors), one row of panels per label.
    :param models: Models in the order of the panels of a row.
    :param dataset_text: Dataset -> text under its bar, in the order of the bars.
    :param colors: Outcome -> colour, in the order of the parts of a bar (from the bottom).
    :param title: Title of the figure.
    :param path: Path of the PNG file.
    :param min_text: Smallest number that is written in its part of a bar.
    """
    fig, axes = plt.subplots(
        len(labels), len(models), figsize=(15, 8.5), sharey=True, layout="constrained"
    )
    for row_axes, (label, (label_text, decisions)) in zip(axes, labels.items(), strict=True):
        n_per_bar = set()
        for ax, model in zip(row_axes, models, strict=True):
            rows = counts[(counts["label"] == label) & (counts["model"] == model)]
            rows = rows.set_index("dataset").loc[list(dataset_text)]
            n_per_bar |= set(rows[list(colors)].sum(axis=1))
            bottom = pd.Series(0, index=rows.index)
            for (outcome, color), decision in zip(colors.items(), decisions, strict=True):
                bars = ax.bar(
                    list(dataset_text.values()),
                    rows[outcome],
                    bottom=bottom,
                    color=color,
                    label=f"{outcome} ({decision})",
                )
                texts = [str(n) if n >= min_text else "" for n in rows[outcome]]
                ax.bar_label(bars, labels=texts, label_type="center", fontsize=9)
                bottom = bottom + rows[outcome]
            ax.set_title(f"{model} – {label_text}")
            ax.tick_params(axis="x", labelsize=8)
        n_text = f"{n_per_bar.pop()} per bar" if len(n_per_bar) == 1 else "per bar"
        row_axes[0].set_ylabel(f"{label_text} recordings ({n_text})")
        row_axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), title=label_text)
    fig.suptitle(title)
    save_figure(fig, path)
