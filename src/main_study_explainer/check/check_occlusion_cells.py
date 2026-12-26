import numpy as np
import pandas as pd

from main_study_explainer.background.make_background import make_background
from main_study_explainer.config import CHECK_TOLERANCE
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.grid.replace_cell import replace_cell
from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_explainer.methods.occlusion_map import occlusion_map
from main_study_explainer.scores.explained_from_scorer import explained_from_scorer
from main_study_explainer.spectrogram.compute_stft import compute_stft
from main_study_explainer.spectrogram.invert_stft import invert_stft
from main_study_explainer.torch_model.make_forward import make_forward
from main_study_explainer.torch_model.stft_tensor import stft_tensor
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio


def check_occlusion_cells(recording, model, predict, model_name: str, args) -> pd.DataFrame:
    """captum Occlusion (noise background, main grid) against our own way for three cells.

    Own way: replace_cell -> invert_stft (librosa) -> the scorer's predict function; the
    importance is score of the plain input - score with the cell replaced. The three cells are
    ones where the captum window and replace_cell cover the same bins and frames: first row and
    column, middle row and column, last but one row and column.

    :param recording: Row of recordings_for_model (the first recording of the model).
    :param model: Loaded model.
    :param predict: The scorer's predict function of the model.
    :param model_name: Key of config.MODELS.
    :param args: Command line arguments (audio_dir, variant, mode, device).
    :returns: One row per cell: cell, row, column, captum, own, difference, ok
        (|difference| <= CHECK_TOLERANCE).
    """
    path = audio_file_path(args.audio_dir, recording.dataset, recording.file_id, args.variant)
    waveform = read_audio(path)
    model_input = prepare_input(waveform, args.mode, model_name)
    grid = make_grid(len(model_input), model_name, "main")
    stft = compute_stft(model_input)
    background = compute_stft(make_background(waveform, args.mode, model_name, "noise"))
    forward = make_forward(model, model_name, len(model_input))
    captum = occlusion_map(
        forward, stft_tensor(stft, args.device), stft_tensor(background, args.device), grid
    )["map"]
    plain = explained_from_scorer(*predict(model, model_input, args.device))
    rows, columns = captum.shape
    cells = [
        ("first", 0, 0),
        ("middle", rows // 2, columns // 2),
        ("last but one", rows - 2, columns - 2),
    ]
    table = []
    for name, row, column in cells:
        changed = invert_stft(replace_cell(stft, background, grid, row, column), len(model_input))
        own = plain - explained_from_scorer(
            *predict(model, changed.astype(np.float32), args.device)
        )
        difference = float(captum[row, column]) - own
        table.append(
            {
                "cell": name,
                "row": row,
                "column": column,
                "captum": float(captum[row, column]),
                "own": own,
                "difference": difference,
                "ok": abs(difference) <= CHECK_TOLERANCE,
            }
        )
    return pd.DataFrame(table)
