from main_study_runner.config import RUNS


def run_params(run: str, resample_via_hz: int) -> tuple[str, dict, str]:
    """Modification, parameters and output format of one run for audio-modifier.

    :param run: A key of RUNS, e.g. "gain_-6".
    :param resample_via_hz: Value of the column resample_via_hz of the recording; used only by
        the run "resample".
    :returns: (modification, params, output_format), e.g. ("gain", {"gain_db": -6.0},
        "wav-float"); params is a new dictionary.
    :raises ValueError: If the run is unknown.
    """
    if run not in RUNS:
        raise ValueError(f"unknown run {run!r}, choose from {list(RUNS)}")
    settings = RUNS[run]
    params = dict(settings["params"])
    if settings["modification"] == "resample":
        params["resample_via_hz"] = float(resample_via_hz)
    return settings["modification"], params, settings["output_format"]
