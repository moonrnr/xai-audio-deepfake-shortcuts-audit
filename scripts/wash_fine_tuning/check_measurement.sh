#!/usr/bin/env bash
# Check of the measurement on dev_2000 of Stage 4 (docs/wash_fine_tuning_plan.md, sections 8.2 and
# 8.3, step 9c) on the pod, a few minutes: a) the same scores and silence shares as the existing
# program and notebook 19d, b) the same weights of a short training with and without the
# measurement, c) the time and the row of the measurement of epoch 0 on all 2,000 recordings. Its
# own folders (outputs/wash_fine_tuning/check_measurement/<time>/); the output also goes to the log
# file. Exit code 0 = OK, 1 = something is wrong.
#
#   bash scripts/wash_fine_tuning/check_measurement.sh

VENV="${CHECK_MEASUREMENT_VENV:-/workspace/venv}"        # Python environment
LOG_FILE=outputs/wash_fine_tuning/check_measurement.log  # the output of the last check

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
python scripts/wash_fine_tuning/check_measurement.py 2>&1 | tee -a "$LOG_FILE"
exit "${PIPESTATUS[0]}"
