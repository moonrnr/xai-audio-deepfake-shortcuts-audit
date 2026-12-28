from pathlib import Path

import pandas as pd

from main_study_explainer.config import MODELS, SAMPLE_RATE_HZ
from notebook_utils.xai.before_after_line_times import before_after_line_times
from notebook_utils.xai.before_after_rows import before_after_rows
from notebook_utils.xai.before_after_spectrograms import before_after_spectrograms
from notebook_utils.xai.config import ORIGINAL_FULL_DPI
from notebook_utils.xai.full_line_times import full_line_times
from notebook_utils.xai.original_full_axis import original_full_axis
from notebook_utils.xai.original_full_title import original_full_title
from notebook_utils.xai.plot_before_after_figure import plot_before_after_figure
from notebook_utils.xai.read_model_input import read_model_input


def plot_original_full_figure(
    case: pd.Series,
    audio_dir: str | Path,
    original_dir: str | Path,
    full_dir: str | Path,
    path: str | Path,
) -> None:
    """The figure of one case of notebooks 17a-17d: the maps of the unchanged recording in the
    mode original (left, run 03) and in the mode full (right, run 05).

    Each column gets the spectrogram of its own model input. Both columns have the same time
    axis (original_full_axis); the part without data has diagonal lines. The start and
    end of speech are drawn in both columns (nothing was removed); right also a dash-dotted line
    where the input of the mode original ends, if the recording is longer. Saved with
    ORIGINAL_FULL_DPI, so every PNG file stays under 1000 KB.

    :param case: Row of original_full_cases (nr, model, dataset, file_id, true_label, seconds,
        input, scores and decisions).
    :param audio_dir: Folder with the dataset folders (outputs/main_study/modified_files).
    :param original_dir: Folder of the maps of run 03 (mode original).
    :param full_dir: Folder of the maps of run 05 (mode full).
    :param path: Path of the PNG file.
    """
    input_samples = MODELS[case["model"]]["input_samples"]
    waveform, original_input = read_model_input(
        audio_dir, case["dataset"], case["file_id"], case["model"], "identity", "original"
    )
    _, full_input = read_model_input(
        audio_dir, case["dataset"], case["file_id"], case["model"], "identity", "full"
    )
    line_times = [
        before_after_line_times(waveform, input_samples, False, True),
        full_line_times(waveform, input_samples),
    ]
    rows = before_after_rows(
        case, original_dir, full_dir, ("original", "full"), (None, waveform.size / SAMPLE_RATE_HZ)
    )
    axis = original_full_axis(waveform.size, input_samples)
    plot_before_after_figure(
        before_after_spectrograms([original_input, full_input]),
        rows,
        line_times,
        [f"original: 4.04 s – {case['input']}", "full: whole recording"],
        original_full_title(case),
        path,
        ORIGINAL_FULL_DPI,
        axis["end"],
        axis["no_data"],
    )
