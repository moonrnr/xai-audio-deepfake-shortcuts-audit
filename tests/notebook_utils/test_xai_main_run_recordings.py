import pandas as pd

from notebook_utils.xai.changed_share_table import changed_share_table


def pairs():
    """aasist: 2 bona fide (1 changed) and 2 spoof (none changed) after trim; one other run."""
    rows = [
        ("A", "bonafide", "trim_both", True),
        ("B", "bonafide", "trim_both", False),
        ("C", "spoof", "trim_both", False),
        ("D", "spoof", "trim_both", False),
        ("A", "bonafide", "gain_-6", False),
    ]
    return pd.DataFrame(
        [
            {
                "model": "aasist",
                "dataset": "01_asvspoof_2019",
                "file_id": file_id,
                "label": label,
                "run": run,
                "decision_changed": changed,
            }
            for file_id, label, run, changed in rows
        ]
    )


def test_changed_share_table_counts_all_and_drawn():
    """Only the chosen run counts; "all" includes the drawn recording A."""
    drawn = pd.DataFrame({"dataset": ["01_asvspoof_2019"], "file_id": ["A"]})
    table = changed_share_table(pairs(), drawn, ["trim_both"], "label").set_index("label")
    assert table.loc["bonafide", ["n_all", "changed_all", "share_all"]].tolist() == [2, 1, 50.0]
    assert table.loc["bonafide", ["n_drawn", "changed_drawn", "share_drawn"]].tolist() == [
        1,
        1,
        100,
    ]
    assert table.loc["spoof", ["n_all", "changed_all", "n_drawn"]].tolist() == [2, 0, 0]


def test_changed_share_table_matches_dataset_and_file_id():
    """The same file_id in another dataset is not drawn."""
    drawn = pd.DataFrame({"dataset": ["02_asvspoof_2021_la"], "file_id": ["A"]})
    table = changed_share_table(pairs(), drawn, ["trim_both"], "label")
    assert table["n_drawn"].sum() == 0
