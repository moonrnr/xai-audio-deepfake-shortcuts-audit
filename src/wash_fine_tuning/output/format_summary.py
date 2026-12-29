def format_summary(model_name: str, summaries: list[dict]) -> str:
    """Text of the summary printed at the end: for every part the rows or maps that are ready,
    the expected number, the number of errors and the message of every error. No analysis.

    :param model_name: "aasist_l" or "aasist".
    :param summaries: part_summary of every part that was run.
    :returns: The summary, several lines without a final newline.
    """
    lines = [f"Summary of {model_name}:"]
    for summary in summaries:
        lines.append(
            f"  {summary['part']:<7} {summary['ready']} of {summary['expected']} ready, "
            f"{len(summary['errors'])} errors"
        )
        lines += [f"      error {message}" for message in summary["errors"]]
    return "\n".join(lines)
