from pathlib import Path

import pandas as pd

from main_study_explainer.background.make_background import make_background
from notebook_utils.xai.hide_cell import hide_cell
from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.read_model_input import read_model_input
from notebook_utils.xai.spectrogram_db import spectrogram_db
from notebook_utils.xai.strongest_cells import strongest_cells


def occlusion_example(
    recording: pd.Series,
    model_name: str,
    maps_dir: str | Path,
    audio_dir: str | Path,
    backgrounds: list[str],
) -> dict:
    """Everything for the figure "how occlusion works": the strongest cell of the first
    background's map, hidden with every background.

    The changed spectrograms are real (hide_cell), all in dB relative to the unchanged input.
    The score with the cell hidden needs no model: score of the recording - value of the map.

    :param recording: Row of pilot_recordings (dataset, file_id, label, score_<model>).
    :param model_name: Model whose occlusion maps are used.
    :param maps_dir: Folder of the maps (main_study_explainer_output).
    :param audio_dir: Folder with the dataset folders (outputs/main_study/modified_files).
    :param backgrounds: e.g. ["zeros", "noise"]; the cell is taken from the first one.
    :returns: {"spectrograms": [unchanged, one per background], "titles", "scores" (score
        before, then one per background), "cell": {"s": (start, end), "hz": (low, high)}}.
    """
    waveform, model_input = read_model_input(
        audio_dir, recording["dataset"], recording["file_id"], model_name
    )
    maps = [
        read_map(maps_dir, model_name, "occlusion", background, recording["file_id"])
        for background in backgrounds
    ]
    cell = strongest_cells(maps[0]["values"], 1).iloc[0]
    row, column = int(cell["row"]), int(cell["column"])
    score = recording[f"score_{model_name}"]
    spectrograms = [spectrogram_db(model_input)]
    for background in backgrounds:
        fill = make_background(waveform, "original", model_name, background)
        hidden = hide_cell(model_input, fill, model_name, row, column)
        spectrograms.append(spectrogram_db(hidden, reference=model_input))
    s_edges, hz_edges = maps[0]["s_edges"], maps[0]["hz_edges"]
    return {
        "spectrograms": spectrograms,
        "titles": ["original"] + [f"cell hidden with {background}" for background in backgrounds],
        "scores": [score] + [score - one_map["values"][row, column] for one_map in maps],
        "cell": {
            "s": (s_edges[column], s_edges[column + 1]),
            "hz": (hz_edges[row], hz_edges[row + 1]),
        },
    }
