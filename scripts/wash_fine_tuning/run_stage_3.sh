#!/usr/bin/env bash
# Stage 3 of docs/wash_fine_tuning_plan.md on the pod (step 6): the Grad-CAM maps of the unchanged
# AASIST-L ("before") for the list of Stage 3 (eval_300, the 300 recordings of Stage 1): 300 maps,
# no scores (the scores of these recordings are the ones of Stage 1).
#
#   bash scripts/wash_fine_tuning/run_stage_3.sh        full run (a few minutes)
#   bash scripts/wash_fine_tuning/run_stage_3.sh test   short test: --limit 2 (2 recordings per
#                                                       label = 4 recordings, 4 maps), own folders
#                                                       and log
#
# Start it in tmux; it starts no tmux itself and installs nothing. Only the settings are here; the
# run itself (progress screen, log file, Ctrl+C, continuing, summary, exit code) is the common part
# run_wash.sh. Ctrl+C stops the run; the same command continues it (maps that exist are skipped).
# Exit code 1 when maps are missing.

# ---- Settings ----------------------------------------------------------------------------------
VENV="${STAGE_3_VENV:-/workspace/venv}"            # Python environment (STAGE_3_VENV: tests)
AUDIO_DIR=/workspace/data/main_study/modified_files # <dataset>/identity/<id>.wav
MODEL_REPO=/workspace/repos/aasist                 # the authors' repository (config, weights)
LISTS=results/wash_fine_tuning/19a_wash_lists_output/lists.csv  # configuration file of 19a
STAGE=3                                             # the row of this stage and list in LISTS
LIST=eval_300
PARTS="maps"                                        # no scores
MAPS="grad_cam"
OUTPUT_DIR=results/wash_fine_tuning/stage_3         # CSV results
RAW_DIR=outputs/wash_fine_tuning/stage_3_raw        # raw Grad-CAM results (.npz)
LOG_FILE=outputs/wash_fine_tuning/stage_3_run.log   # everything the program prints, continued
TITLE="WASH STAGE 3"
DESCRIPTION="AASIST-L before the training, Grad-CAM maps of eval_300"
REFRESH_SECONDS="${STAGE_3_REFRESH:-10}"            # the screen is drawn again every ... seconds
LIMIT=""                                            # all recordings
if [ "${1:-}" = "test" ]; then
  OUTPUT_DIR=outputs/wash_fine_tuning/stage_3_test
  RAW_DIR=outputs/wash_fine_tuning/stage_3_test_raw
  LOG_FILE=outputs/wash_fine_tuning/stage_3_test_run.log
  TITLE="WASH STAGE 3, SHORT TEST"
  LIMIT="--limit 2"
elif [ -n "${1:-}" ]; then
  echo "unknown argument: $1 (nothing or 'test')"
  exit 2
fi
# -------------------------------------------------------------------------------------------------

ARGUMENT="${1:-}"
SCRIPT=scripts/wash_fine_tuning/run_stage_3.sh
source "$(dirname "${BASH_SOURCE[0]}")/run_wash.sh"
