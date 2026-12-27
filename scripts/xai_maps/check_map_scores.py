"""Do the maps of an XAI run belong to the right audio files? Run on the Mac, in the repo folder,
after the explainer logs are copied back from the pod (the 13b files are only on the Mac):

  PYTHONPATH=src python scripts/xai_maps/check_map_scores.py \\
      --output-dir results/main_study/main_study_explainer_output_run_04 \\
      --speech-variant trim_both --songs-variant lowpass_3000

Run 05 (mode full, unchanged recordings; also with only the maps of the short test):

  PYTHONPATH=src python scripts/xai_maps/check_map_scores.py \\
      --output-dir results/main_study/main_study_explainer_output_run_05 \\
      --models aasist rawnet2 wav2vec_la wav2vec_df --mode full \\
      --recordings results/main_study/15a_xai_recordings_output/15a_xai_recordings.csv

The explainer log has the score of the model input of every map (score_recording). It must be the
score of the modification study (notebook 13b, the mode of --mode, default original) of the file
that was read: for the variant identity score_before, for another variant score_after of that run.
Works also while a run is not finished: it compares what is there and says "no log yet" for the
other models; with --recordings it also says how many recordings of the list have no score yet.
Exit code 1 if a score differs by more than the tolerance or is missing in 13b.
"""

import argparse
import csv
import sys
from pathlib import Path

from xai_progress import model_variant

from main_study_explainer.config import LOG_NAME, MODELS

PAIRS_DIR = Path("results/main_study/13b_main_study_compare_scores_output")
PAIRS_FILES = ["13b_speech_pairs.csv", "13b_music_pairs.csv"]
TOLERANCE = 0.001


def expected_scores(pairs_paths, variants, mode="original"):
    """Score of the modification study for every model, dataset and file_id.

    :param pairs_paths: The 13b pair files (one row per model, recording and run).
    :param variants: Model -> variant whose file it read ("identity" = unmodified).
    :param mode: Mode of the scores.
    :returns: (model, dataset, file_id) -> score: score_before for identity (the same in every
        run row), otherwise score_after of the run with the name of the variant.
    """
    scores = {}
    for path in pairs_paths:
        with open(path, encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                variant = variants.get(row["model"])
                if variant is None or row["mode"] != mode:
                    continue
                key = (row["model"], row["dataset"], row["file_id"])
                if variant == "identity":
                    scores[key] = float(row["score_before"])
                elif row["run"] == variant:
                    scores[key] = float(row["score_after"])
    return scores


def compare(log_rows, expected, tolerance=TOLERANCE):
    """Compares score_recording of the log rows "ok" with the expected scores.

    :param log_rows: Rows of explainer logs (model, dataset, file_id, status, score_recording).
    :param expected: expected_scores().
    :param tolerance: Largest allowed difference.
    :returns: {"recordings": n, "largest": largest difference, "outside": [(key, log score,
        expected score)], "missing": [keys without a score in 13b]} over all recordings.
    """
    largest_per_key, log_scores = {}, {}
    for row in log_rows:
        if row["status"] != "ok" or not row["score_recording"]:
            continue
        key = (row["model"], row["dataset"], row["file_id"])
        score = float(row["score_recording"])
        log_scores[key] = score
        if key in expected:
            difference = abs(score - expected[key])
            largest_per_key[key] = max(difference, largest_per_key.get(key, 0.0))
    outside = [
        (key, log_scores[key], expected[key])
        for key, difference in sorted(largest_per_key.items())
        if difference > tolerance
    ]
    missing = sorted(key for key in log_scores if key not in expected)
    largest = max(largest_per_key.values(), default=0.0)
    return {
        "recordings": len(log_scores),
        "largest": largest,
        "outside": outside,
        "missing": missing,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", required=True, help="folder of the maps of the run")
    parser.add_argument("--speech-variant", default="identity")
    parser.add_argument("--songs-variant", default="identity")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--pairs-dir", default=str(PAIRS_DIR))
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--mode", default="original", help="mode of the scores in 13b")
    parser.add_argument("--recordings", help="list of the run: also count the recordings not done")
    args = parser.parse_args(argv)

    variants = {m: model_variant(m, args.speech_variant, args.songs_variant) for m in args.models}
    pairs = [Path(args.pairs_dir) / name for name in PAIRS_FILES]
    absent = [str(path) for path in pairs if not path.is_file()]
    if absent:
        print(f"PROBLEM: the files of notebook 13b are missing: {', '.join(absent)}")
        return 1
    expected = expected_scores(pairs, variants, args.mode)
    print(f"Scores of the maps in {args.output_dir} against notebook 13b (mode {args.mode})")
    listed = []
    if args.recordings:
        with open(args.recordings, encoding="utf-8", newline="") as file:
            listed = list(csv.DictReader(file))
    problems = 0
    for model in args.models:
        log_path = Path(args.output_dir) / MODELS[model]["folder"] / LOG_NAME.format(model=model)
        if not log_path.is_file():
            print(f"  {model:<12} no log yet")
            continue
        with open(log_path, encoding="utf-8", newline="") as file:
            result = compare(list(csv.DictReader(file)), expected, args.tolerance)
        within = result["recordings"] - len(result["outside"]) - len(result["missing"])
        print(
            f"  {model:<12} {variants[model]:<13} {within} of {result['recordings']} recordings "
            f"within {args.tolerance:g} (largest difference {result['largest']:.2g})"
        )
        for (_, dataset, file_id), score, wanted in result["outside"][:10]:
            print(f"      {dataset} {file_id}: log {score:.6f}, 13b {wanted:.6f}")
        for _, dataset, file_id in result["missing"][:10]:
            print(f"      {dataset} {file_id}: no score in 13b")
        if args.recordings:
            own = [row for row in listed if row["dataset"] in MODELS[model]["datasets"]]
            print(
                f"      {len(own) - result['recordings']} of {len(own)} recordings of the list "
                "have no score in the log yet"
            )
        problems += len(result["outside"]) + len(result["missing"])
    print("ALL OK" if not problems else f"{problems} recordings do not fit")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
