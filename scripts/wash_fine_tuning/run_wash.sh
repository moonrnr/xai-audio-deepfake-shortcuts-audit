#!/usr/bin/env bash
# The common part of the run scripts of wash_fine_tuning on the pod (run_stage_2.sh,
# run_stage_3.sh, ...). It is only loaded by them ("source"), after their settings block, and never
# started directly. It reads the list of the stage from LISTS, starts the program, draws the
# progress with wash_progress.py, handles Ctrl+C and writes the summary.
#
# Settings that the script gives: VENV, AUDIO_DIR, MODEL_REPO, LISTS, STAGE, LIST, PARTS, MAPS
# (empty without the part maps), OUTPUT_DIR, RAW_DIR, LOG_FILE, TITLE, DESCRIPTION,
# REFRESH_SECONDS, LIMIT and SCRIPT (its path, for the message how to continue); the argument of
# the script ("" or "test") is in ARGUMENT. Optional (empty or not set: as in Stages 2 and 3):
# WEIGHTS (a saved epoch, --weights), BACKGROUNDS (of IG and feature ablation, --backgrounds) and
# EXTRA_OPTIONS (more options of the program, e.g. --device cpu in a test on the Mac).
#
# Everything the program prints goes only to the log file (continued by every start), the
# summary at the end to the screen and to the log file. Ctrl+C stops
# the run; the same command continues it (maps that exist are skipped). Exit code 1 when maps or
# scores are missing.

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  echo "run_wash.sh is only loaded by the run scripts of a stage. Start one of them:"
  for script in "$(dirname "$0")"/run_stage_*.sh; do
    grep -q "run_wash.sh" "$script" && echo "  bash $script"
  done
  exit 2
fi

set -u
# the project folder is two folders above this file, whatever its name
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR" || exit 1
source "$VENV/bin/activate" || { echo "no environment $VENV"; exit 1; }
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
mkdir -p "$(dirname "$LOG_FILE")"

say() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC')  $*" >> "$LOG_FILE"; }

# the list of this stage: column 4 (file) of the row with stage = STAGE and list = LIST
RECORDINGS=$(awk -F, -v stage="$STAGE" -v name="$LIST" '$1 == stage && $3 == name {print $4; exit}' \
  "$LISTS" 2>/dev/null)
if [ -z "$RECORDINGS" ]; then
  say "no list $LIST of stage $STAGE in $LISTS"
  echo "no list $LIST of stage $STAGE in $LISTS"
  exit 1
fi

# --maps and --raw-dir only with the part maps
MAP_OPTIONS=""
case " $PARTS " in *" maps "*) MAP_OPTIONS="--maps $MAPS --raw-dir $RAW_DIR" ;; esac

WEIGHTS="${WEIGHTS:-}"
BACKGROUNDS="${BACKGROUNDS:-}"
EXTRA_OPTIONS="${EXTRA_OPTIONS:-}"
[ -n "$WEIGHTS" ] && EXTRA_OPTIONS="--weights $WEIGHTS $EXTRA_OPTIONS"
[ -n "$BACKGROUNDS" ] && MAP_OPTIONS="$MAP_OPTIONS --backgrounds $BACKGROUNDS"

STARTED=$(date +%s)
COMMAND="python -m wash_fine_tuning --recordings $RECORDINGS --parts $PARTS $MAP_OPTIONS \
--audio-dir $AUDIO_DIR --model-repo $MODEL_REPO --output-dir $OUTPUT_DIR $LIMIT $EXTRA_OPTIONS"
PROGRESS=(python scripts/wash_fine_tuning/wash_progress.py)
MAP_LIST=()
case " $PARTS " in *" maps "*) MAP_LIST=(--maps $MAPS) ;; esac
[ -n "$BACKGROUNDS" ] && MAP_LIST+=(--backgrounds $BACKGROUNDS)
# shellcheck disable=SC2206  # PARTS, MAPS and LIMIT are split into words on purpose
OPTIONS=(--recordings "$RECORDINGS" --parts $PARTS ${MAP_LIST[@]+"${MAP_LIST[@]}"}
  --output-dir "$OUTPUT_DIR" --run-log "$LOG_FILE" --started "$STARTED" --title "$TITLE"
  --description "$DESCRIPTION" $LIMIT
  --command-text "bash $SCRIPT $ARGUMENT")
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
  echo "The same command continues the run: bash $SCRIPT $ARGUMENT"
  exit 130
}

say "start ${ARGUMENT:-full run} in $PROJECT_DIR, code at commit $(git rev-parse HEAD 2>/dev/null)"
source scripts/wash_fine_tuning/script_time.sh
start_time "$LOG_FILE" "${PART_TIME_LABEL:-total time}"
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
"${PROGRESS[@]}" summary "${OPTIONS[@]}" >> "$LOG_FILE" 2>&1
say "end, exit code of the program $CODE, of the summary $SUMMARY"
[ "$CODE" -eq 0 ] && [ "$SUMMARY" -eq 0 ] && exit 0
exit 1
