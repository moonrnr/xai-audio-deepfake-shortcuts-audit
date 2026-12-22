import time
from datetime import datetime, timezone
from pathlib import Path

from audio_modifier.modify_file_with_report import EXPECTED_ERRORS, modify_file_with_report
from main_study_runner.config import RUNS
from main_study_runner.log.append_log_row import append_log_row
from main_study_runner.paths.decoded_path import decoded_path
from main_study_runner.paths.output_path import output_path
from main_study_runner.processing.decode_codec_file import decode_codec_file
from main_study_runner.resume.is_done import is_done
from main_study_runner.runs.run_params import run_params

# status of a step in the runner log -> result returned to the caller
RESULTS = {"ok": "done", "error": "error", "crash": "crash"}


def run_recording(
    recording: dict,
    run: str,
    output_dir: str | Path,
    paths: dict[str, Path],
    ok_paths: dict[str, set[str]],
) -> dict[str, str | None]:
    """Run one run of the main study for one recording: audio-modifier with --report and, for a
    codec run, the decoding of the codec file to WAV float. A step that is done (is_done) is
    skipped; every step that runs gets one row in the runner log.

    An expected error of audio-modifier is written to its report (status "error"); any other
    exception is written only to the log (status "crash", no report row) and does not stop the
    runner. A KeyboardInterrupt stops it (audio-modifier first removes a file without an "ok"
    row). A codec file written again gets a new WAV: its old WAV is removed first, so it never
    counts as decoded from the new file.

    :param recording: One row of the list of recordings with dataset, file_id, path and
        resample_via_hz.
    :param run: A key of RUNS.
    :param output_dir: Folder of all audio files.
    :param paths: Report and log of the dataset (dataset_paths).
    :param ok_paths: {"modify": output paths with an "ok" row in the report, "decode": WAV paths
        with an "ok" decode row in the log}; updated by this function.
    :returns: {"modify": ..., "decode": ...}, each "done", "skipped", "error" or "crash";
        "decode" is None for a run without a codec or when the codec file failed.
    """
    dataset, file_id = recording["dataset"], recording["file_id"]
    input_path = Path(recording["path"])
    modification, params, output_format = run_params(run, recording["resample_via_hz"])
    out_path = output_path(output_dir, dataset, run, file_id)
    step_values = {"dataset": dataset, "run": run, "file_id": file_id}
    result = {"modify": None, "decode": None}

    if is_done(out_path, ok_paths["modify"]):
        result["modify"] = "skipped"
    else:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        start = time.perf_counter()
        num_samples = None
        try:
            row = modify_file_with_report(
                input_path,
                out_path,
                modification,
                paths["report"],
                params=params,
                output_format=output_format,
                overwrite=True,
            )
            status = row["status"]
            error = None if status == "ok" else row["error"]
            if status == "ok":
                num_samples = int(row["num_samples_after"])
        except Exception as exception:  # one failed run must not stop the others
            status = "crash"
            error = f"{type(exception).__name__}: {' '.join(str(exception).split())}"
        seconds = time.perf_counter() - start
        append_log_row(
            paths["log"],
            {
                "timestamp_utc": timestamp,
                **step_values,
                "step": "modify",
                "input_path": str(input_path),
                "output_path": str(out_path),
                "status": status,
                "error": error,
                "seconds": round(seconds, 3),
                "num_samples": num_samples,
            },
        )
        if status == "ok":
            ok_paths["modify"].add(str(out_path))
        result["modify"] = RESULTS[status]

    if RUNS[run]["modification"] != "codec" or result["modify"] not in ("done", "skipped"):
        return result

    wav_path = decoded_path(out_path)
    if result["modify"] == "skipped" and is_done(wav_path, ok_paths["decode"]):
        result["decode"] = "skipped"
        return result
    ok_paths["decode"].discard(str(wav_path))
    wav_path.unlink(missing_ok=True)

    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    start = time.perf_counter()
    num_samples = None
    error = None
    try:
        num_samples = decode_codec_file(out_path, wav_path)
        status = "ok"
    except EXPECTED_ERRORS as exception:
        status = "error"
        error = " ".join(str(exception).split()) or type(exception).__name__
    except Exception as exception:  # one failed run must not stop the others
        status = "crash"
        error = f"{type(exception).__name__}: {' '.join(str(exception).split())}"
    seconds = time.perf_counter() - start
    append_log_row(
        paths["log"],
        {
            "timestamp_utc": timestamp,
            **step_values,
            "step": "decode",
            "input_path": str(out_path),
            "output_path": str(wav_path),
            "status": status,
            "error": error,
            "seconds": round(seconds, 3),
            "num_samples": num_samples,
        },
    )
    if status == "ok":
        ok_paths["decode"].add(str(wav_path))
    result["decode"] = RESULTS[status]
    return result
