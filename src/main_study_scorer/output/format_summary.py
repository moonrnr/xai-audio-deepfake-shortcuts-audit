from collections import Counter

RESULTS = ["scored", "skipped", "error"]


def format_summary(counts: dict[str, dict[str, Counter]], seconds: float) -> str:
    """Text of the summary printed at the end: per dataset and mode the number of files scored,
    skipped (already scored) and with an error, and the total time.

    :param counts: Dataset -> mode -> Counter with the keys of RESULTS (score_dataset).
    :param seconds: Time of the whole command in seconds.
    :returns: The summary, several lines without a final newline.
    """
    lines = ["Summary (scored / skipped / error):"]
    for dataset, modes in counts.items():
        parts = []
        for mode, counter in modes.items():
            numbers = " / ".join(str(counter[result]) for result in RESULTS)
            parts.append(f"{mode} {numbers}")
        lines.append(f"  {dataset}: " + ", ".join(parts))
    lines.append(f"Time: {seconds:.0f} s ({seconds / 3600:.2f} h)")
    return "\n".join(lines)
