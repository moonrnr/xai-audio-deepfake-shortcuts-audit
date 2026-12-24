import gc
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from main_study_explainer.config import DEFAULT_RAW_DIR
from main_study_explainer.output.append_explainer_log_row import append_explainer_log_row
from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.write_map_csv import write_map_csv
from main_study_explainer.output.write_raw_npz import write_raw_npz
from main_study_explainer.processing.compute_map import compute_map


def run_map(job: tuple, csv_path: Path, context: dict, args) -> bool:
    """Compute, write and log one map; an error (also out of GPU memory) is written to the log
    with its full message, the memory is freed and the program goes on.

    The raw result (--save-raw) is written before the map, so an existing map file always means
    that everything of this map is written (the next run skips it).

    :param job: (method, map name, background or None).
    :param csv_path: Path of the map file (map_path).
    :param context: Values of the recording (explain_recording), with "base_row" and "log_path".
    :param args: Command line arguments (model, grid, mode, save_raw).
    :returns: True if the map was written, False on an error.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    method, map_name, background = job
    row = {
        **context["base_row"],
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # IG with another number of steps is its own method in the log (e.g. "ig_200"); with
        # 50 steps the map name is "ig", so the row is as before
        "method": map_name if method == "ig" else method,
        "map": map_name,
        "background": background or "",
        "score_recording": context["score_recording"],
        "score_background": context["score_background"].get(background, ""),
    }
    start = time.perf_counter()
    try:
        result = compute_map(method, map_name, background, context)
        if args.save_raw:
            raw_path = map_path(
                DEFAULT_RAW_DIR,
                args.model,
                map_name,
                background,
                args.grid,
                args.mode,
                context["file_id"],
                ".npz",
            )
            write_raw_npz(raw_path, result["raw"], result["axes"])
        write_map_csv(csv_path, result["map"], result["hz_edges"], result["s_edges"])
        row["status"] = "ok"
        row["map_sum"] = float(np.nansum(result["map"]))
        row["convergence_delta"] = "" if result["delta"] is None else result["delta"]
        row["raw_shape"] = "x".join(str(size) for size in result["raw"].shape)
    except Exception as error:
        row["status"] = "error"
        row["error"] = f"{type(error).__name__}: {error}"
    row["seconds"] = round(time.perf_counter() - start, 3)
    if row["status"] == "error":
        gc.collect()
        torch.cuda.empty_cache()
    append_explainer_log_row(context["log_path"], row)
    print(
        f"   {map_name} {background or ''}: {row['status']} ({row['seconds']} s) "
        f"{row.get('error', '')}",
        flush=True,
    )
    return row["status"] == "ok"
