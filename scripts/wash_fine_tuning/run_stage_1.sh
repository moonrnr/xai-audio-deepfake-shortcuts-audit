#!/usr/bin/env bash
# Stage 1 of docs/wash_fine_tuning_plan.md on the pod: scores, Grad-CAM maps and map times of
# AASIST-L, then scores and Grad-CAM maps of the large AASIST (only to check the new code).
#
#   bash scripts/wash_fine_tuning/run_stage_1.sh        full run
#   bash scripts/wash_fine_tuning/run_stage_1.sh test   short test: --limit 2, own folders, own log
#
# Start it in tmux; it starts no tmux itself and installs nothing. A new start continues: finished
# parts and existing maps are skipped, and the log file is continued. An error of the first model
# does not stop the second one; the exit code is 1 when one of them had an error.

# ---- Settings ----------------------------------------------------------------------------------
VENV="${STAGE_1_VENV:-/workspace/venv}"         # Python environment (STAGE_1_VENV only for tests)
AUDIO_DIR=/workspace/data/main_study/modified_files  # <dataset>/<identity|trim_both>/<id>.wav
MODEL_REPO=/workspace/repos/aasist              # the authors' repository (config, weights)
RUNS=("aasist_l:scores maps times" "aasist:scores maps")  # model:parts, one after another
OUTPUT_DIR=results/wash_fine_tuning/stage_1      # CSV results
RAW_DIR=outputs/wash_fine_tuning/stage_1_raw     # raw Grad-CAM results (.npz)
LOG_FILE=outputs/wash_fine_tuning/stage_1_run.log  # everything printed, continued
LIMIT=""                                         # all recordings
if [ "${1:-}" = "test" ]; then
  OUTPUT_DIR=outputs/wash_fine_tuning/stage_1_test
  RAW_DIR=outputs/wash_fine_tuning/stage_1_test_raw
  LOG_FILE=outputs/wash_fine_tuning/stage_1_test_run.log
  LIMIT="--limit 2"                              # the first 2 recordings per label
elif [ -n "${1:-}" ]; then
  echo "unknown argument: $1 (nothing or 'test')"
  exit 2
fi
# -------------------------------------------------------------------------------------------------

set -u
# the project folder is two folders above this script, whatever its name
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR" || exit 1
source "$VENV/bin/activate" || { echo "no environment $VENV"; exit 1; }
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
mkdir -p "$(dirname "$LOG_FILE")"

say() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC')  $*" | tee -a "$LOG_FILE"; }

say "start ${1:-full run} in $PROJECT_DIR, code at commit $(git rev-parse HEAD 2>/dev/null)"
FAILED=0
for run in "${RUNS[@]}"; do
  model="${run%%:*}"
  parts="${run#*:}"
  command="python -m wash_fine_tuning --model $model --part $parts --audio-dir $AUDIO_DIR \
--model-repo $MODEL_REPO --output-dir $OUTPUT_DIR --raw-dir $RAW_DIR $LIMIT"
  say "$command"
  $command 2>&1 | tee -a "$LOG_FILE"
  status=${PIPESTATUS[0]}
  say "$model finished with exit code $status"
  [ "$status" -ne 0 ] && FAILED=1
done
say "end, exit code $FAILED"
exit $FAILED
