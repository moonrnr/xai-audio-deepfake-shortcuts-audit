import numpy as np
import pandas as pd

from main_study_explainer.config import MODELS, SAMPLE_RATE_HZ


def original_full_cases(
    speech_cases: pd.DataFrame, long_cases: pd.DataFrame, scores: pd.DataFrame
) -> pd.DataFrame:
    """The cases of notebooks 17a-17d: the speech cases of 15b and the long cases of 15h that are
    not in 15b, with their scores in the mode original and in the mode full.

    :param speech_cases: Table 1 of notebook 15b (speech cases).
    :param long_cases: Table 2 of notebook 15h (nr_in_15b empty = not in 15b).
    :param scores: 13b_speech_before_after.csv (mode full, run trim_both is used).
    :returns: Columns nr, model, true_label, dataset, file_id, seconds, input ("repeated", "cut"
        or "same length" in the mode original), score_original, decision_original, score_full,
        decision_full, score_full_after, decision_full_after; sorted by nr. Decision: real if
        the score is above 0, else fake.
    """
    cases = pd.concat([speech_cases, long_cases[long_cases["nr_in_15b"].isna()]])
    full = scores[(scores["mode"] == "full") & (scores["run"] == "trim_both")]
    full = full[
        ["model", "dataset", "file_id", "score_before", "score_after", "num_samples_before"]
    ]
    cases = cases.merge(
        full.rename(columns={"score_before": "score_full", "score_after": "score_full_after"}),
        on=["model", "dataset", "file_id"],
        how="left",
        validate="1:1",
    )
    input_samples = cases["model"].map(lambda model: MODELS[model]["input_samples"])
    samples = cases["num_samples_before"]
    cases["seconds"] = samples / SAMPLE_RATE_HZ
    cases["input"] = np.select(
        [samples < input_samples, samples > input_samples], ["repeated", "cut"], "same length"
    )
    cases["score_original"] = cases["score_before"]
    for name in ("original", "full", "full_after"):
        cases[f"decision_{name}"] = np.where(cases[f"score_{name}"] > 0, "real", "fake")
    columns = ["nr", "model", "true_label", "dataset", "file_id", "seconds", "input"]
    for name in ("original", "full", "full_after"):
        columns += [f"score_{name}", f"decision_{name}"]
    return cases[columns].sort_values("nr").reset_index(drop=True)
