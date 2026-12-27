import pandas as pd

from notebook_utils.xai.config import DATASET_TEXT, LABEL_TEXT


def original_full_title(case: pd.Series) -> str:
    """Title of the figure of one case of notebooks 17a-17d in two lines, e.g.

    #19 | rawnet2 | DF_E_2171603 (ASVspoof 2021 DF) | 1.09 s
    true label: spoof | original: fake, score -4.54 | full: real, score 6.36

    :param case: Row of original_full_cases.
    :returns: The title.
    """
    return (
        f"#{case['nr']} | {case['model']} | {case['file_id']} "
        f"({DATASET_TEXT[case['dataset']]}) | {case['seconds']:.2f} s\n"
        f"true label: {LABEL_TEXT[case['true_label']]} | "
        f"original: {case['decision_original']}, score {case['score_original']:.2f} | "
        f"full: {case['decision_full']}, score {case['score_full']:.2f}"
    )
