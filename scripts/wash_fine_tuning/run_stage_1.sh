#!/usr/bin/env bash
# Stage 1 of docs/wash_fine_tuning_plan.md on the pod (step 2): scores of AASIST-L for the list of
# Stage 1 (eval_300, 300 recordings), with and without silence, modes original and full:
# 1200 rows.
#
#   bash scripts/wash_fine_tuning/run_stage_1.sh        full run
#   bash scripts/wash_fine_tuning/run_stage_1.sh test   short test: --limit 2 (4 recordings,
#                                                       16 rows), own folder, own log
#
# Start it in tmux; it starts no tmux itself and installs nothing. A new start continues: a
# finished score file is skipped, and the log file is continued. The exit code is the one of the
# program (0 = all rows ok).

# ---- Settings ----------------------------------------------------------------------------------
VENV="${STAGE_1_VENV:-/workspace/venv}"         # Python environment (STAGE_1_VENV only for tests)
AUDIO_DIR=/workspace/data/main_study/modified_files  # <dataset>/<identity|trim_both>/<id>.wav
MODEL_REPO=/workspace/repos/aasist              # the authors' repository (config, weights)
LISTS=results/wash_fine_tuning/19a_wash_lists_output/lists.csv  # configuration file of 19a
STAGE=1                                          # the row of this stage in LISTS
OUTPUT_DIR=results/wash_fine_tuning/stage_1      # CSV results
LOG_FILE=outputs/wash_fine_tuning/stage_1_run.log  # everything printed, continued
LIMIT=""                                         # all recordings
if [ "${1:-}" = "test" ]; then
  OUTPUT_DIR=outputs/wash_fine_tuning/stage_1_test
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

# the list of this stage: column 4 (file) of the first row with stage = STAGE
RECORDINGS=$(awk -F, -v stage="$STAGE" '$1 == stage {print $4; exit}' "$LISTS" 2>/dev/null)
if [ -z "$RECORDINGS" ]; then
  say "no list of stage $STAGE in $LISTS"
  exit 1
fi

say "start ${1:-full run} in $PROJECT_DIR, code at commit $(git rev-parse HEAD 2>/dev/null)"
source scripts/wash_fine_tuning/script_time.sh
start_time "$LOG_FILE"
command="python -m wash_fine_tuning --recordings $RECORDINGS --parts scores \
--audio-dir $AUDIO_DIR --model-repo $MODEL_REPO --output-dir $OUTPUT_DIR $LIMIT"
say "$command"
$command 2>&1 | tee -a "$LOG_FILE"
status=${PIPESTATUS[0]}
exit "$status"
