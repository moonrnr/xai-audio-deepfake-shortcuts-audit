#!/usr/bin/env bash
# Main XAI run: computes all explanation maps of the run, one model after another, and shows the
# progress on the screen. On the pod (prepared with scripts/setup/setup_runpod.sh), from any folder:
#
#   bash scripts/xai_maps/run_xai_maps.sh
#
# Started again after an interruption, it goes on: the explainer skips the maps that are there.
# Everything the explainer prints goes only to the log file. Nothing is ever deleted.

# ---- Settings ----------------------------------------------------------------------------------
# (XAI_REPO_DIR, XAI_VENV, XAI_AUDIO_DIR and XAI_REFRESH_SECONDS change a value only for tests)
RUN=03                                         # number of the run (output folder, log file)
REPO_DIR="${XAI_REPO_DIR:-/workspace/xai-audio-deepfake-shortcuts-audit}"  # repo on the pod
VENV="${XAI_VENV:-/workspace/venv}"            # Python environment of setup_runpod.sh
RECORDINGS=results/main_study/15a_xai_recordings_output/15a_xai_recordings.csv  # list (15a)
AUDIO_DIR="${XAI_AUDIO_DIR:-/workspace/data/main_study/modified_files}"  # <dataset>/identity/*.wav
OUTPUT_DIR=results/main_study/main_study_explainer_output_run_$RUN       # maps and explainer logs
RAW_DIR=outputs/main_study/main_study_explainer_raw   # raw results (--save-raw; set by the explainer)
RAW_BEFORE=${RAW_DIR}_before_run_$RUN          # the old raw folder is moved here, once
LOG_FILE=outputs/main_study/main_study_explainer_logs/${RUN}_xai_maps.log  # all output, continued
MODELS=(aasist rawnet2 wav2vec_la wav2vec_df sonics_5s sonics_120s)  # one after another
METHODS=(feature_ablation ig grad_cam)         # explanation methods
BACKGROUND=all                                 # zeros and noise (feature_ablation and IG)
IG_STEPS=200                                   # steps of Integrated Gradients
GRID=main                                      # 0.1 s x 500 Hz
MODE=original                                  # length handling of the authors
EXPLAINER_VERSION=0.4.0                        # the version the run was planned with
NEEDED_GB=2.5                                  # free disk space needed (maps ~80 MB, raw ~1.9 GB)
REFRESH_SECONDS="${XAI_REFRESH_SECONDS:-30}"   # the progress is drawn again every ... seconds
# -------------------------------------------------------------------------------------------------

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARTED=$(date +%s)
COUNT=${#MODELS[@]}
LOCK_DIR="${LOG_FILE%.log}.lock"
WATCH_PID=""
RUNNING=""

row() { printf '  %-22s %-25s %s\n' "$1" "$2" "$3"; }
stop_start() { [ -n "$1" ] && echo "$1"; echo "Nothing was started."; exit 1; }
now() { TZ=Europe/Warsaw date '+%Y-%m-%d %H:%M:%S %Z'; }
log_line() { echo "=== $(now)  $*" >> "$LOG_FILE"; }

# xai_progress.py with the settings of this script: progress <command> [options]
PROGRESS_OPTIONS=(--recordings "$RECORDINGS" --audio-dir "$AUDIO_DIR" --output-dir "$OUTPUT_DIR"
  --raw-dir "$RAW_DIR" --models "${MODELS[@]}" --methods "${METHODS[@]}" --ig-steps "$IG_STEPS"
  --grid "$GRID" --mode "$MODE" --needed-gb "$NEEDED_GB" --refresh "$REFRESH_SECONDS"
  --started "$STARTED")
progress() {
  local command=$1
  shift
  python "$SCRIPT_DIR/xai_progress.py" "$command" "${PROGRESS_OPTIONS[@]}" "$@"
}

stop_watch() {  # stops the drawing of the progress
  if [ -n "$WATCH_PID" ]; then
    kill "$WATCH_PID" 2>/dev/null
    wait "$WATCH_PID" 2>/dev/null
    WATCH_PID=""
  fi
}

on_interrupt() {  # Ctrl+C: the explainer got it too and stops; the maps that are there stay
  stop_watch
  if [ -n "$RUNNING" ]; then
    log_line "$RUNNING, end, stopped with Ctrl+C"
  fi
  echo
  echo "Stopped with Ctrl+C. The finished maps are kept."
  echo "The same command continues the run: bash scripts/xai_maps/run_xai_maps.sh"
  exit 130
}

release_lock() { rm -f "$LOCK_DIR/pid"; rmdir "$LOCK_DIR" 2>/dev/null; }

echo
echo "XAI maps, run $RUN"
echo

cd "$REPO_DIR" 2>/dev/null || stop_start "PROBLEM: the repo folder $REPO_DIR does not exist."
[ -f "$VENV/bin/activate" ] || stop_start "PROBLEM: the Python environment $VENV does not exist."
# shellcheck disable=SC1091
source "$VENV/bin/activate"
export PYTHONPATH=src
mkdir -p "$(dirname "$LOG_FILE")"

# ---- One run at a time: a lock folder with the number of the process ---------------------------
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  OTHER=""
  for _ in 1 2 3; do  # the other start may be just writing its number
    OTHER=$(cat "$LOCK_DIR/pid" 2>/dev/null)
    [ -n "$OTHER" ] && break
    sleep 1
  done
  if [ -n "$OTHER" ] && ps -p "$OTHER" -o args= 2>/dev/null | grep -q run_xai_maps; then
    echo "Run $RUN is already running in another window (process $OTHER)."
    stop_start "Go to that window to see the progress."
  fi
  # otherwise the lock is left over from a run that did not end (e.g. the pod was restarted)
fi
echo $$ > "$LOCK_DIR/pid.tmp" && mv "$LOCK_DIR/pid.tmp" "$LOCK_DIR/pid"
trap release_lock EXIT
trap on_interrupt INT

# ---- Checks ------------------------------------------------------------------------------------
echo "Checks"
VERSION=$(python -m main_study_explainer --version 2>&1)
if [ "$VERSION" = "main-study-explainer $EXPLAINER_VERSION" ]; then
  row "explainer version" "$EXPLAINER_VERSION" OK
elif [ "${VERSION#main-study-explainer }" != "$VERSION" ]; then
  row "explainer version" "${VERSION#main-study-explainer }" PROBLEM
  stop_start "The explainer has version ${VERSION#main-study-explainer }, the run needs $EXPLAINER_VERSION."
else
  row "explainer version" "does not start" PROBLEM
  stop_start "python -m main_study_explainer --version fails: $(echo "$VERSION" | tail -n 1)"
fi
progress check || stop_start ""

read -r DONE EXPECTED <<< "$(progress count)"
if [ -d "$RAW_DIR" ] && [ ! -e "$RAW_BEFORE" ] && [ "$DONE" -eq 0 ]; then
  mv "$RAW_DIR" "$RAW_BEFORE" && row "old raw folder" "moved, now:" OK && echo "    $RAW_BEFORE"
fi
echo

# ---- The models, one after another -------------------------------------------------------------
NUMBER=0
for MODEL in "${MODELS[@]}"; do
  NUMBER=$((NUMBER + 1))
  progress todo --model "$MODEL" || continue  # all maps of the model are there: not loaded
  MODEL_STARTED=$(date +%s)
  RUNNING="model $NUMBER of $COUNT: $MODEL"
  log_line "$RUNNING, start"
  # started directly (not through the function), so WATCH_PID is the Python program itself
  python "$SCRIPT_DIR/xai_progress.py" watch "${PROGRESS_OPTIONS[@]}" --model "$MODEL" \
    --model-started "$MODEL_STARTED" &
  WATCH_PID=$!
  python -m main_study_explainer --model "$MODEL" --method "${METHODS[@]}" \
    --background "$BACKGROUND" --ig-steps "$IG_STEPS" --grid "$GRID" --mode "$MODE" --save-raw \
    --recordings "$RECORDINGS" --audio-dir "$AUDIO_DIR" --output-dir "$OUTPUT_DIR" \
    >> "$LOG_FILE" 2>&1
  CODE=$?
  stop_watch
  log_line "$RUNNING, end, exit code $CODE"
  RUNNING=""
done

# ---- Summary -----------------------------------------------------------------------------------
progress summary
