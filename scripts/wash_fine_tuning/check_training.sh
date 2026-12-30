#!/usr/bin/env bash
# Check of the training program of Stage 4 (docs/wash_fine_tuning_plan.md, sections 8.1 and 8.2,
# step 9b) on the pod, a few minutes: 64 recordings of train_5160, 3 epochs, runs with and without
# the penalty and a run that is stopped and continued, in its own folders
# (outputs/wash_fine_tuning/check_training/<time>/). The output also goes to the log file. Exit
# code 0 = OK, 1 = something is wrong.
#
#   bash scripts/wash_fine_tuning/check_training.sh

VENV="${CHECK_TRAINING_VENV:-/workspace/venv}"        # Python environment
LOG_FILE=outputs/wash_fine_tuning/check_training.log  # the output of the last check

set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR" || exit 1
source "$VENV/bin/activate" || { echo "no environment $VENV"; exit 1; }
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
mkdir -p "$(dirname "$LOG_FILE")"
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC')  start, code at commit $(git rev-parse HEAD 2>/dev/null)" | tee "$LOG_FILE"
source scripts/wash_fine_tuning/script_time.sh
start_time "$LOG_FILE"
python scripts/wash_fine_tuning/check_training.py 2>&1 | tee -a "$LOG_FILE"
exit "${PIPESTATUS[0]}"
