from collections import Counter

from main_study_runner.config import STEPS

RESULTS = ["done", "skipped", "error", "crash"]


def format_summary(counts: dict[str, dict[str, Counter]], seconds: float) -> str:
    """Text of the summary printed at the end: per dataset and step the number of steps done,
    skipped, with an error and with a crash, and the total time.

    :param counts: Dataset -> run_dataset result ({"modify": Counter, "decode": Counter}).
    :param seconds: Time of the whole command in seconds.
    :returns: The summary, several lines without a final newline.
    """
    lines = ["Summary (done / skipped / error / crash):"]
    for dataset, steps in counts.items():
        parts = []
        for step in STEPS:
            numbers = " / ".join(str(steps[step][result]) for result in RESULTS)
            parts.append(f"{step} {numbers}")
        lines.append(f"  {dataset}: " + ", ".join(parts))
    lines.append(f"Time: {seconds:.0f} s ({seconds / 3600:.2f} h)")
    return "\n".join(lines)
