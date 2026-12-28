from matplotlib.axes import Axes


def draw_speech_bounds(ax: Axes, times: dict[str, list[float]], color: str) -> None:
    """Thin vertical lines: dashed where the speech starts and ends, dotted where a repeated
    copy of the recording begins, dash-dotted where the model input of the mode original ends
    (only if times has the key "cut").

    :param ax: Axes to draw on.
    :param times: speech_bound_times (or full_line_times, with "cut").
    :param color: Line colour (white on the spectrogram, black on the maps).
    """
    for time in times["start"] + times["end"]:
        ax.axvline(time, color=color, linestyle="--", linewidth=0.8)
    for time in times["repeat"]:
        ax.axvline(time, color=color, linestyle=":", linewidth=1.0)
    for time in times.get("cut", []):
        ax.axvline(time, color=color, linestyle="-.", linewidth=1.0)
