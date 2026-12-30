#!/usr/bin/env bash
# Stage 4 of docs/wash_fine_tuning_plan.md on the pod (steps 10, 12 and 14, sections 8.2-8.4): the
# runs of the training program (python -m wash_fine_tuning.training). Every run starts from the
# weights of the authors, trains on train_5160, measures dev_2000 before the training and after
# every epoch (--measure) and uses the same seed.
#
#   bash scripts/wash_fine_tuning/run_stage_4.sh trials     step 10: the three penalty strengths,
#                                                           BatchNorm stored
#   bash scripts/wash_fine_tuning/run_stage_4.sh batchnorm  step 12: the chosen strength with
#                                                           BatchNorm updated
#   bash scripts/wash_fine_tuning/run_stage_4.sh final      step 14: washed (the chosen strength)
#                                                           and control (strength 0)
#   bash scripts/wash_fine_tuning/run_stage_4.sh test       the three trials with a few recordings,
#                                                           in outputs/wash_fine_tuning/stage_4_test/
#
# Fill in CHOSEN_STRENGTH after the trials (notebook 19f), CHOSEN_BATCHNORM and FINAL_EPOCHS after
# the BatchNorm trial. Start it in tmux. The lines of the program go to the screen and to the log
# file (continued by every start). An error in one run does not stop the next ones; the exit code
# is then 1. The same command continues: finished epochs and measurements are skipped. At the end
# a table with all rows of measurements.csv of these runs; the dependence is never shown.

# ---- Settings ----------------------------------------------------------------------------------
VENV="${STAGE_4_VENV:-/workspace/venv}"        # Python environment (STAGE_4_VENV: tests)
LISTS=results/wash_fine_tuning/19a_wash_lists_output/lists.csv  # configuration file of 19a
STAGE=4                                         # the rows of this stage in LISTS
TRAIN_LIST=train_5160                           # the recordings of the training
MEASURE_LIST=dev_2000                           # the recordings of the measurement
STRENGTHS="0.01 0.1 1"                          # step 10: the penalty strengths of the trials
TRIAL_EPOCHS=2                                  # steps 10 and 12: epochs of every trial
SEED=0                                          # the same for every run
CHOSEN_STRENGTH=""                              # after the trials: one of STRENGTHS
CHOSEN_BATCHNORM=""                             # after the BatchNorm trial: stored or updated
FINAL_EPOCHS=""                                 # epochs of washed and control
MODELS_DIR=outputs/wash_fine_tuning/stage_4     # the saved models (not in git)
RESULTS_DIR=results/wash_fine_tuning/stage_4    # settings, steps and measurements of every run
TEST_DIR=outputs/wash_fine_tuning/stage_4_test  # the word test: models and results
TEST_LIMIT=2                                    # the word test: training recordings per label
TEST_MEASURE=4                                  # the word test: measured recordings per label
EXTRA_OPTIONS="${STAGE_4_EXTRA:-}"              # more options of the program (tests on the Mac)
# -------------------------------------------------------------------------------------------------

SCRIPT=scripts/wash_fine_tuning/run_stage_4.sh
WORD="${1:-}"
case "$WORD" in
  trials | batchnorm | final | test) ;;
  *) echo "usage: bash $SCRIPT trials | batchnorm | final | test"; exit 2 ;;
esac

set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR" || exit 1

# a setting that this word needs must be filled in, and must be one of its allowed values
need() {
  for name in "$@"; do
    if [ -z "${!name}" ]; then
      echo "$name is empty: fill it in in the settings at the top of $SCRIPT (after the trials)"
      exit 2
    fi
  done
}
check_choices() {
  if [ -n "$CHOSEN_STRENGTH" ] && ! [[ " $STRENGTHS " == *" $CHOSEN_STRENGTH "* ]]; then
    echo "CHOSEN_STRENGTH=$CHOSEN_STRENGTH is not one of the strengths of the trials ($STRENGTHS)"
    exit 2
  fi
  if [ -n "$CHOSEN_BATCHNORM" ] && [ "$CHOSEN_BATCHNORM" != stored ] && [ "$CHOSEN_BATCHNORM" != updated ]; then
    echo "CHOSEN_BATCHNORM=$CHOSEN_BATCHNORM must be stored or updated"
    exit 2
  fi
}
case "$WORD" in
  batchnorm) need CHOSEN_STRENGTH ;;
  final) need CHOSEN_STRENGTH CHOSEN_BATCHNORM FINAL_EPOCHS ;;
esac
check_choices

source "$VENV/bin/activate" || { echo "no environment $VENV"; exit 1; }
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

# the lists of this stage: column 4 (file) of the row with stage = STAGE and list = the name
list_file() { awk -F, -v stage="$STAGE" -v name="$1" '$1 == stage && $3 == name {print $4; exit}' "$LISTS"; }
TRAIN=$(list_file "$TRAIN_LIST")
MEASURE=$(list_file "$MEASURE_LIST")
if [ -z "$TRAIN" ] || [ -z "$MEASURE" ]; then
  echo "no list $TRAIN_LIST or $MEASURE_LIST of stage $STAGE in $LISTS"
  exit 1
fi

LIMIT=()
if [ "$WORD" = test ]; then
  MODELS_DIR="$TEST_DIR/models"
  RESULTS_DIR="$TEST_DIR/results"
  LIMIT=(--limit "$TEST_LIMIT")
  # a small measurement list: the first TEST_MEASURE recordings per label of the measurement list
  mkdir -p "$TEST_DIR"
  SMALL="$TEST_DIR/${MEASURE_LIST}_first_${TEST_MEASURE}.csv"
  python -c "import pandas as pd, sys; t = pd.read_csv(sys.argv[1], dtype=str); \
t.groupby('label', sort=False).head(int(sys.argv[2])).to_csv(sys.argv[3], index=False)" \
    "$MEASURE" "$TEST_MEASURE" "$SMALL" || exit 1
  MEASURE="$SMALL"
fi
LOG_FILE="outputs/wash_fine_tuning/stage_4_${WORD}.log"
mkdir -p "$(dirname "$LOG_FILE")"
say() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC')  $*" | tee -a "$LOG_FILE"; }

FAILED=()
TABLE_RUNS=()
run() {  # run NAME OPTIONS...: one run of the program; an error does not stop the next run
  local name="$1"
  shift
  TABLE_RUNS+=("$name")
  # shellcheck disable=SC2086  # EXTRA_OPTIONS is split into words on purpose
  local command=(python -m wash_fine_tuning.training --recordings "$TRAIN" --measure "$MEASURE"
    --run "$name" --seed "$SEED" --models-dir "$MODELS_DIR" --results-dir "$RESULTS_DIR"
    "${LIMIT[@]+"${LIMIT[@]}"}" "$@" $EXTRA_OPTIONS)
  say "start $name: ${command[*]}"
  "${command[@]}" 2>&1 | tee -a "$LOG_FILE"
  local code=${PIPESTATUS[0]}
  say "end $name, exit code $code"
  [ "$code" -eq 0 ] || FAILED+=("$name")
}

say "start $WORD in $PROJECT_DIR, code at commit $(git rev-parse HEAD 2>/dev/null)"
case "$WORD" in
  trials | test)
    for strength in $STRENGTHS; do
      run "trial_$strength" --strength "$strength" --epochs "$TRIAL_EPOCHS" --batchnorm stored
    done
    ;;
  batchnorm)
    # the trial with the same strength is shown next to it in the table
    TABLE_RUNS+=("trial_$CHOSEN_STRENGTH")
    run "batchnorm_updated_$CHOSEN_STRENGTH" --strength "$CHOSEN_STRENGTH" \
      --epochs "$TRIAL_EPOCHS" --batchnorm updated
    ;;
  final)
    run washed --strength "$CHOSEN_STRENGTH" --epochs "$FINAL_EPOCHS" --batchnorm "$CHOSEN_BATCHNORM"
    run control --strength 0 --epochs "$FINAL_EPOCHS" --batchnorm "$CHOSEN_BATCHNORM"
    ;;
esac

python scripts/wash_fine_tuning/stage_4_table.py --results-dir "$RESULTS_DIR" --runs "${TABLE_RUNS[@]}" \
  | tee -a "$LOG_FILE"
if [ ${#FAILED[@]} -gt 0 ]; then
  say "end $WORD: ${#FAILED[@]} runs with an error: ${FAILED[*]}; the same command continues"
  exit 1
fi
say "end $WORD: all runs finished"
exit 0
