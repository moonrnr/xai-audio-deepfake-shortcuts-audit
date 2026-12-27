from pathlib import Path

import pandas as pd

from main_study_explainer.config import MODELS
from notebook_utils.xai.before_after_line_times import before_after_line_times
from notebook_utils.xai.before_after_rows import before_after_rows
from notebook_utils.xai.before_after_spectrograms import before_after_spectrograms
from notebook_utils.xai.case_title import case_title
from notebook_utils.xai.config import AFTER_TEXT, AFTER_VARIANT
from notebook_utils.xai.plot_before_after_figure import plot_before_after_figure
from notebook_utils.xai.read_model_input import read_model_input


def plot_case_figure(
    case: pd.Series,
    audio_dir: str | Path,
    before_dir: str | Path,
    after_dir: str | Path,
    path: str | Path,
) -> None:
    """The figure of one case of notebook 15b: the maps before (run 03) and after (run 04).

    Before = the version identity of the recording, after = trim_both (speech) or lowpass_3000
    (songs), config.AFTER_VARIANT. Each column gets the spectrogram of its own model input; the
    start and end of speech are drawn only before. sonics_120s: the spectrogram is averaged over
    20 frames (0.2 s), only for display, so the PNG file stays small.

    :param case: Row of a table of notebook 15b (nr, model, dataset, file_id, true_label, change,
        score_before, score_after).
    :param audio_dir: Folder with the dataset folders (outputs/main_study/modified_files).
    :param before_dir: Folder of the maps of run 03.
    :param after_dir: Folder of the maps of run 04.
    :param path: Path of the PNG file.
    """
    model = MODELS[case["model"]]
    is_song = model.get("input") == "sonics"
    kind = "song" if is_song else "speech"
    waveforms, inputs = zip(
        *[
            read_model_input(audio_dir, case["dataset"], case["file_id"], case["model"], variant)
            for variant in ("identity", AFTER_VARIANT[kind])
        ],
        strict=True,
    )
    line_times = [
        before_after_line_times(waveform, model["input_samples"], is_song, with_speech)
        for waveform, with_speech in zip(waveforms, (True, False), strict=True)
    ]
    plot_before_after_figure(
        before_after_spectrograms(list(inputs), 20 if case["model"] == "sonics_120s" else 1),
        before_after_rows(case, before_dir, after_dir),
        line_times,
        ["before", AFTER_TEXT[kind]],
        case_title(case),
        path,
    )
