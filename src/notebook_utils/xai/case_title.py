import pandas as pd

from notebook_utils.xai.config import DATASET_TEXT, LABEL_TEXT


def case_title(case: pd.Series) -> str:
    """Title of the figure of one case in two lines, e.g.

    #6 | aasist | LA_E_8664488 (ASVspoof 2019 LA)
    true label: spoof | decision: fake → real | score: -0.17 → 1.09

    :param case: Row of a table of notebook 15b (nr, model, file_id, dataset, true_label, change,
        score_before, score_after).
    :returns: The title.
    """
    before, after = case["change"].split(" -> ")
    return (
        f"#{case['nr']} | {case['model']} | {case['file_id']} ({DATASET_TEXT[case['dataset']]})\n"
        f"true label: {LABEL_TEXT[case['true_label']]} | decision: {before} → {after} | "
        f"score: {case['score_before']:.2f} → {case['score_after']:.2f}"
    )
