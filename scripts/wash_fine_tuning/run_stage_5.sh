#!/usr/bin/env bash
# Stage 5 of docs/wash_fine_tuning_plan.md on the pod (step 16, section 9): the tests after the
# washing, all on eval_300 (the list of stage 5 in lists.csv), five parts in this order:
#
#   washed_10, control_10  epoch 10 of Stage 4: scores; Grad-CAM, IG and feature ablation with
#                          the background noise (1,200 scores and 900 maps each)
#   before                 the weights of the authors: IG and feature ablation with noise
#                          (600 maps; its scores and Grad-CAM maps are the ones of Stages 1 and 3)
#   washed_5, control_5    epoch 5 of Stage 4: scores and Grad-CAM (1,200 scores and 300 maps each)
#
#   bash scripts/wash_fine_tuning/run_stage_5.sh        full run
#   bash scripts/wash_fine_tuning/run_stage_5.sh test   short test: --limit 2 (4 recordings per
#                                                       part), own folders and log; first the
#                                                       check of the loading (2 + 2 recordings of
#                                                       dev_2000 with washed, epoch 10)
#
# Before the start: washed must have the strength 1 and control the strength 0, and the epochs 5
# and 10 must be saved (stage_5_checks.py runs). Every part is one start of the common part
# run_wash.sh (progress screen, Ctrl+C, summary) with its own results folder
# results/wash_fine_tuning/stage_5/<part>/. An error in one part does not stop the next ones; the
# exit code is then 1. Ctrl+C stops the whole script. The same command continues: maps and score
# files that are complete are skipped. Everything goes also to the log file (continued by every
# start). Start it in tmux; it starts no tmux itself and installs nothing.

# ---- Settings ----------------------------------------------------------------------------------
VENV="${STAGE_5_VENV:-/workspace/venv}"                 # Python environment (STAGE_5_VENV: tests)
AUDIO_DIR="${STAGE_5_AUDIO_DIR:-/workspace/data/main_study/modified_files}"  # eval_300
CHECK_AUDIO_DIR="${STAGE_5_CHECK_AUDIO_DIR:-/workspace/data/wash_fine_tuning/modified_files}"  # dev_2000
MODEL_REPO="${STAGE_5_MODEL_REPO:-/workspace/repos/aasist}"  # the authors' repository
LISTS=results/wash_fine_tuning/19a_wash_lists_output/lists.csv  # configuration file of 19a
STAGE=5                                                  # the row of this stage and list in LISTS
LIST=eval_300
STAGE_4_MODELS="${STAGE_5_STAGE_4_MODELS:-outputs/wash_fine_tuning/stage_4}"  # epoch_<k>.pt
STAGE_4_RESULTS="${STAGE_5_STAGE_4_RESULTS:-results/wash_fine_tuning/stage_4}"  # settings.json
MAIN_EPOCH=10                                            # the main result
EXTRA_EPOCH=5                                            # the additional result
BACKGROUND=noise                                         # of IG and feature ablation
OUTPUT_ROOT=results/wash_fine_tuning/stage_5             # CSV results, one folder per part
RAW_ROOT=outputs/wash_fine_tuning/stage_5_raw            # raw Grad-CAM results, one per part
LOG_FILE=outputs/wash_fine_tuning/stage_5_run.log        # everything, continued by every start
REFRESH_SECONDS="${STAGE_5_REFRESH:-10}"                 # the screen is drawn again every ... s
EXTRA_OPTIONS="${STAGE_5_EXTRA:-}"                       # more options (e.g. --device cpu)
LIMIT=""                                                 # all recordings
CHECK_LIMIT=2                                            # the check of the loading: per label
if [ "${1:-}" = "test" ]; then
  OUTPUT_ROOT=outputs/wash_fine_tuning/stage_5_test
  RAW_ROOT=outputs/wash_fine_tuning/stage_5_test_raw
  LOG_FILE=outputs/wash_fine_tuning/stage_5_test_run.log
  LIMIT="--limit 2"
elif [ -n "${1:-}" ]; then
  echo "unknown argument: $1 (nothing or 'test')"
  exit 2
fi
PART_NAMES="washed_10 control_10 before washed_5 control_5"
# -------------------------------------------------------------------------------------------------

ARGUMENT="${1:-}"
SCRIPT=scripts/wash_fine_tuning/run_stage_5.sh
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR" || exit 1
source "$VENV/bin/activate" || { echo "no environment $VENV"; exit 1; }
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
mkdir -p "$(dirname "$LOG_FILE")"
say() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC')  $*" | tee -a "$LOG_FILE"; }

# the settings of one part (run_wash.sh): its weights, parts, maps and backgrounds
part_settings() {
  WEIGHTS=""
  BACKGROUNDS="$BACKGROUND"
  case "$1" in
    washed_10 | control_10)
      WEIGHTS="$STAGE_4_MODELS/${1%_*}/epoch_$MAIN_EPOCH.pt"
      PARTS="scores maps"
      MAPS="grad_cam ig feature_ablation" ;;
    before)
      PARTS="maps"
      MAPS="ig feature_ablation" ;;
    washed_5 | control_5)
      WEIGHTS="$STAGE_4_MODELS/${1%_*}/epoch_$EXTRA_EPOCH.pt"
      PARTS="scores maps"
      MAPS="grad_cam"
      BACKGROUNDS="" ;;
  esac
  OUTPUT_DIR="$OUTPUT_ROOT/$1"
  RAW_DIR="$RAW_ROOT/$1"
  DESCRIPTION="${1%_*}, ${WEIGHTS:-the weights of the authors}: $PARTS ($MAPS) of eval_300"
}

say "start ${ARGUMENT:-full run} in $PROJECT_DIR, code at commit $(git rev-parse HEAD 2>/dev/null)"
source scripts/wash_fine_tuning/script_time.sh
start_time "$LOG_FILE"
say "check of the runs of Stage 4"
python scripts/wash_fine_tuning/stage_5_checks.py runs --models-dir "$STAGE_4_MODELS" \
  --results-dir "$STAGE_4_RESULTS" --epochs "$EXTRA_EPOCH" "$MAIN_EPOCH" 2>&1 | tee -a "$LOG_FILE"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "the runs of Stage 4 are not right; nothing was started"; exit 1; }

if [ "$ARGUMENT" = test ]; then
  # the check of the loading: the program with washed, epoch 10 on 2 + 2 recordings of dev_2000
  DEV=$(awk -F, '$1 == 4 && $3 == "dev_2000" {print $4; exit}' "$LISTS")
  CHECK_DIR="$OUTPUT_ROOT/loading_check"
  # shellcheck disable=SC2086  # EXTRA_OPTIONS is split into words on purpose
  CHECK=(python -m wash_fine_tuning --recordings "$DEV" --parts scores --limit "$CHECK_LIMIT"
    --weights "$STAGE_4_MODELS/washed/epoch_$MAIN_EPOCH.pt" --audio-dir "$CHECK_AUDIO_DIR"
    --model-repo "$MODEL_REPO" --output-dir "$CHECK_DIR" $EXTRA_OPTIONS)
  say "check of the loading: ${CHECK[*]}"
  CHECK_STARTED=$(date +%s)
  "${CHECK[@]}" >> "$LOG_FILE" 2>&1
  CODE=$?
  if [ "$CODE" -eq 0 ]; then
    python scripts/wash_fine_tuning/stage_5_checks.py loading \
      --scores "$CHECK_DIR/aasist_l/aasist_l_scores.csv" \
      --measured "$STAGE_4_RESULTS/washed/recordings_with_silence.csv" --epoch "$MAIN_EPOCH" \
      --expected $((2 * CHECK_LIMIT)) 2>&1 | tee -a "$LOG_FILE"
    CODE=${PIPESTATUS[0]}
  fi
  time_line "$LOG_FILE" "time of the check of the loading" "$CHECK_STARTED"
  [ "$CODE" -eq 0 ] || { say "the check of the loading failed (see $LOG_FILE); nothing was started"; exit 1; }
fi

RESULTS=()
NUMBER=0
for PART in $PART_NAMES; do
  NUMBER=$((NUMBER + 1))
  part_settings "$PART"
  TITLE="WASH STAGE 5, PART $NUMBER OF 5: $PART${LIMIT:+, SHORT TEST}"
  say "part $PART: start"
  PART_TIME_LABEL="time of the part $PART"
  # in a subshell: run_wash.sh ends with exit, and an error does not stop the next part
  ( source "$PROJECT_DIR/scripts/wash_fine_tuning/run_wash.sh" )
  CODE=$?
  say "part $PART: end, exit code $CODE"
  if [ "$CODE" -eq 130 ]; then
    say "stopped with Ctrl+C in part $PART; the same command continues: bash $SCRIPT $ARGUMENT"
    exit 130
  fi
  RESULTS+=("$PART: $([ "$CODE" -eq 0 ] && echo complete || echo "NOT complete (exit code $CODE)")")
done

say "end ${ARGUMENT:-full run}:"
FAILED=0
for line in "${RESULTS[@]}"; do
  echo "  $line" | tee -a "$LOG_FILE"
  case "$line" in *"NOT complete"*) FAILED=1 ;; esac
done
if [ "$FAILED" -eq 1 ]; then
  echo "The same command computes the missing parts: bash $SCRIPT $ARGUMENT" | tee -a "$LOG_FILE"
  exit 1
fi
exit 0
