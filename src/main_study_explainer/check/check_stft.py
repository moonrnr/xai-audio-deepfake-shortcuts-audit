from pathlib import Path

import pandas as pd

from main_study_explainer.check.check_occlusion_cells import check_occlusion_cells
from main_study_explainer.check.check_scores_row import check_scores_row
from main_study_explainer.config import CHECK_CELLS_NAME, CHECK_SCORES_NAME, MODELS


def check_stft(model, predict, model_name: str, recordings: pd.DataFrame, args) -> bool:
    """--check-stft (plan step 1.5): does the STFT and back change the scores, and does captum
    Occlusion give the same importance as our own way? Prints both tables, saves them as CSV in
    the folder of the model and ends with one clear line: ALL OK or the list of problems.

    :param model: Loaded model.
    :param predict: The scorer's predict function of the model.
    :param model_name: Key of config.MODELS.
    :param recordings: Recordings of the model (recordings_for_model).
    :param args: Command line arguments (audio_dir, mode, device, scores_dir, output_dir).
    :returns: True if everything is OK.
    """
    folder = Path(args.output_dir) / MODELS[model_name]["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    problems = []
    rows = []
    for recording in recordings.itertuples():
        try:
            rows.append(check_scores_row(recording, model, predict, model_name, args))
        except Exception as error:
            problems.append(f"{recording.file_id}: {type(error).__name__}: {error}")
    scores = pd.DataFrame(rows)
    if not scores.empty:
        print(scores.to_string(index=False), flush=True)
        scores.to_csv(
            folder / CHECK_SCORES_NAME.format(model=model_name, mode=args.mode), index=False
        )
        if scores["scorer"].isna().any():
            print("WARNING: scorer results missing for some recordings (empty column)")
        problems += [f"{row.file_id}: scores differ" for row in scores.itertuples() if not row.ok]

    try:
        cells = check_occlusion_cells(recordings.iloc[0], model, predict, model_name, args)
        print(cells.to_string(index=False), flush=True)
        cells.to_csv(
            folder / CHECK_CELLS_NAME.format(model=model_name, mode=args.mode), index=False
        )
        problems += [
            f"occlusion cell {row.cell}: differs" for row in cells.itertuples() if not row.ok
        ]
    except Exception as error:
        problems.append(f"occlusion cells: {type(error).__name__}: {error}")

    print("ALL OK" if not problems else "PROBLEMS: " + "; ".join(problems), flush=True)
    return not problems
