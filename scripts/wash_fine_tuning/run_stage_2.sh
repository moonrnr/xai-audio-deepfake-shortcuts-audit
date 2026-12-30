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
# Start it in tmux; it starts no tmux itself and installs nothing. The progress is drawn on the
# screen by wash_progress.py, which only reads files; everything the program prints goes only to
# the log file (continued by every start). Ctrl+C stops the run; the same command continues it
# (maps that exist are skipped). Exit code 1 when maps or scores are missing.

# ---- Settings ----------------------------------------------------------------------------------
VENV="${STAGE_2_VENV:-/workspace/venv}"            # Python environment (STAGE_2_VENV: tests)
AUDIO_DIR=/workspace/data/main_study/modified_files # <dataset>/<identity|trim_both>/<id>.wav
MODEL_REPO=/workspace/repos/aasist                 # the authors' repository (config, weights)
LISTS=results/wash_fine_tuning/19a_wash_lists_output/lists.csv  # configuration file of 19a
STAGE=2                                             # the row of this stage in LISTS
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

set -u
ARGUMENT="${1:-}"
# the project folder is two folders above this script, whatever its name
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR" || exit 1
source "$VENV/bin/activate" || { echo "no environment $VENV"; exit 1; }
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
mkdir -p "$(dirname "$LOG_FILE")"

say() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC')  $*" >> "$LOG_FILE"; }

# the list of this stage: column 4 (file) of the first row with stage = STAGE
RECORDINGS=$(awk -F, -v stage="$STAGE" '$1 == stage {print $4; exit}' "$LISTS" 2>/dev/null)
if [ -z "$RECORDINGS" ]; then
  say "no list of stage $STAGE in $LISTS"
  echo "no list of stage $STAGE in $LISTS"
  exit 1
fi

STARTED=$(date +%s)
COMMAND="python -m wash_fine_tuning --recordings $RECORDINGS --parts $PARTS \
--maps $MAPS --audio-dir $AUDIO_DIR --model-repo $MODEL_REPO --output-dir $OUTPUT_DIR \
--raw-dir $RAW_DIR $LIMIT"
PROGRESS=(python scripts/wash_fine_tuning/wash_progress.py)
# shellcheck disable=SC2206  # PARTS, MAPS and LIMIT are split into words on purpose
OPTIONS=(--recordings "$RECORDINGS" --parts $PARTS --maps $MAPS
  --output-dir "$OUTPUT_DIR" --run-log "$LOG_FILE" --started "$STARTED" --title "$TITLE"
  --description "$DESCRIPTION" $LIMIT
  --command-text "bash scripts/wash_fine_tuning/run_stage_2.sh $ARGUMENT")
WATCH_PID=""

stop_watch() {
  if [ -n "$WATCH_PID" ]; then
    kill "$WATCH_PID" 2>/dev/null
    wait "$WATCH_PID" 2>/dev/null
    WATCH_PID=""
  fi
}

on_interrupt() {  # Ctrl+C: the program got it too and stops; the maps that are there stay
  stop_watch
  say "stopped with Ctrl+C"
  echo
  echo "Stopped with Ctrl+C. The finished maps are kept."
  echo "The same command continues the run: bash scripts/wash_fine_tuning/run_stage_2.sh $ARGUMENT"
  exit 130
}

say "start ${ARGUMENT:-full run} in $PROJECT_DIR, code at commit $(git rev-parse HEAD 2>/dev/null)"
say "$COMMAND"
trap on_interrupt INT
"${PROGRESS[@]}" watch "${OPTIONS[@]}" --refresh "$REFRESH_SECONDS" &
WATCH_PID=$!
$COMMAND >> "$LOG_FILE" 2>&1
CODE=$?
stop_watch
say "the program finished with exit code $CODE"
"${PROGRESS[@]}" summary "${OPTIONS[@]}"
SUMMARY=$?
say "end, exit code of the program $CODE, of the summary $SUMMARY"
[ "$CODE" -eq 0 ] && [ "$SUMMARY" -eq 0 ] && exit 0
exit 1
