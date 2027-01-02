#!/usr/bin/env bash
# Stage 2 of docs/wash_fine_tuning_plan.md on the pod (step 4): scores and the maps of all three
# methods of the unchanged AASIST-L ("before") for the list of Stage 2 (maps_215, 215 recordings):
# 860 score rows and 1,075 maps. The large AASIST is not computed: its results exist from the
# main study.
#
#   bash scripts/wash_fine_tuning/run_stage_2.sh        full run (about 1.5 h)
#   bash scripts/wash_fine_tuning/run_stage_2.sh test   short test: --limit 2 (2 recordings per
#                                                       dataset and label = 16, 64 rows, 80 maps),
#                                                       own folders and log
#
# Start it in tmux; it starts no tmux itself and installs nothing. Only the settings are here; the
# run itself (progress screen, log file, Ctrl+C, continuing, summary, exit code) is the common part
# run_wash.sh. Ctrl+C stops the run; the same command continues it (maps that exist are skipped).
# Exit code 1 when maps or scores are missing.

# ---- Settings ----------------------------------------------------------------------------------
VENV="${STAGE_2_VENV:-/workspace/venv}"            # Python environment (STAGE_2_VENV: tests)
AUDIO_DIR=/workspace/data/main_study/modified_files # <dataset>/<identity|trim_both>/<id>.wav
MODEL_REPO=/workspace/repos/aasist                 # the authors' repository (config, weights)
LISTS=results/wash_fine_tuning/19a_wash_lists_output/lists.csv  # configuration file of 19a
STAGE=2                                             # the row of this stage and list in LISTS
LIST=maps_215
PARTS="scores maps"
MAPS="grad_cam ig feature_ablation"                 # IG 200 steps; IG and FA: zeros and noise
OUTPUT_DIR=results/wash_fine_tuning/stage_2         # CSV results
RAW_DIR=outputs/wash_fine_tuning/stage_2_raw        # raw Grad-CAM results (.npz)
LOG_FILE=outputs/wash_fine_tuning/stage_2_run.log   # everything the program prints, continued
TITLE="WASH STAGE 2"
DESCRIPTION="AASIST-L before the training, maps_215"
REFRESH_SECONDS="${STAGE_2_REFRESH:-10}"            # the screen is drawn again every ... seconds
LIMIT=""                                            # all recordings
if [ "${1:-}" = "test" ]; then
  OUTPUT_DIR=outputs/wash_fine_tuning/stage_2_test
  RAW_DIR=outputs/wash_fine_tuning/stage_2_test_raw
  LOG_FILE=outputs/wash_fine_tuning/stage_2_test_run.log
  TITLE="WASH STAGE 2, SHORT TEST"
  LIMIT="--limit 2"
elif [ -n "${1:-}" ]; then
  echo "unknown argument: $1 (nothing or 'test')"
  exit 2
fi
# -------------------------------------------------------------------------------------------------

ARGUMENT="${1:-}"
SCRIPT=scripts/wash_fine_tuning/run_stage_2.sh
source "$(dirname "${BASH_SOURCE[0]}")/run_wash.sh"
