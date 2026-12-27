#!/usr/bin/env bash
# XAI run 05: the maps of the unchanged speech recordings (as run 03), but in the mode full: the
# model gets the whole recording, not repeated and not cut. Then 16a and 16b can show if the
# repeating of the short recordings changes the results. Only the 4 speech models: SONICS has no
# mode full (it always gets a window of a fixed length), its maps of run 03 stay.
# Two tracks run at the same time; inside a track the models run one after another.
# On the pod, in the repo folder, first the short test (2 recordings, 40 maps), then the long run:
#
#   bash scripts/xai_maps/run_xai_maps_unmodified_full.sh test
#   bash scripts/xai_maps/run_xai_maps_unmodified_full.sh
#
# Both use the same folders, so the long run skips the maps of the test. Started again after an
# interruption, it goes on: the explainer skips the maps that are there. Everything the explainer
# prints goes only to the log file of its track. Nothing is ever deleted.

# ---- Settings ----------------------------------------------------------------------------------
# (XAI_REPO_DIR, XAI_VENV, XAI_AUDIO_DIR and XAI_REFRESH_SECONDS change a value only for tests)
RUN=05                                         # number of the run (output folder, log files)
SPEECH_VARIANT=identity                        # version of the recordings: unchanged
DESCRIPTION="unchanged recordings, mode full"  # line under the title
REPO_DIR="${XAI_REPO_DIR:-/workspace/xai-audio-deepfake-shortcuts-audit}"  # repo on the pod
VENV="${XAI_VENV:-/workspace/venv}"            # Python environment of setup_runpod.sh
LIST=results/main_study/15a_xai_recordings_output/15a_xai_recordings.csv  # list (15a)
AUDIO_DIR="${XAI_AUDIO_DIR:-/workspace/data/main_study/modified_files}"  # <dataset>/<variant>/
OUTPUT_DIR=results/main_study/main_study_explainer_output_run_$RUN       # maps and explainer logs
RAW_DIR=outputs/main_study/main_study_explainer_raw_run_$RUN  # raw results (--save-raw)
EARLIER_OUTPUT_DIR=results/main_study/main_study_explainer_output_run_04  # seconds per map
LOG_DIR=outputs/main_study/main_study_explainer_logs  # <run>_xai_maps_track_<n>.log, locks
MODELS=(aasist rawnet2 wav2vec_la wav2vec_df)  # order of the table
TRACK_1=(wav2vec_la aasist)                    # one after another, at the same time as track 2
TRACK_2=(wav2vec_df rawnet2)
METHODS=(feature_ablation ig grad_cam)         # explanation methods (as run 03)
BACKGROUND=all                                 # zeros and noise (feature_ablation and IG)
IG_STEPS=200                                   # steps of Integrated Gradients
GRID=main                                      # 0.1 s x 500 Hz
MODE=full                                      # the whole recording, not repeated, not cut
EXPLAINER_VERSION=0.5.0                        # --variant and --raw-dir are new in 0.5.0
NEEDED_GB=2.5                                  # free disk space needed (maps and raw results)
REFRESH_SECONDS="${XAI_REFRESH_SECONDS:-30}"   # the progress is drawn again every ... seconds
TEST_DATASET=04_in_the_wild                    # short test: the shortest and the longest
TEST_FILE_IDS=(395 9277)                       # recording of the list (0.67 s and 19.18 s)
# -------------------------------------------------------------------------------------------------

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LONG_COMMAND_TEXT="bash scripts/xai_maps/run_xai_maps_unmodified_full.sh"
case "${1:-}" in
  "")   TEST=no;  RECORDINGS=$LIST; COMMAND_TEXT=$LONG_COMMAND_TEXT ;;
  test) TEST=yes; RECORDINGS=$LOG_DIR/${RUN}_test_recordings.csv
        COMMAND_TEXT="$LONG_COMMAND_TEXT test"; DESCRIPTION="$DESCRIPTION, short test" ;;
  *)    echo "Unknown option: $1 (only: test, or nothing for the long run)"
        echo "Nothing was started."; exit 1 ;;
esac
STARTED=$(date +%s)
COUNT=${#MODELS[@]}
LOCK_DIR="$LOG_DIR/${RUN}_xai_maps.lock"
TRACK_LOGS=("$LOG_DIR/${RUN}_xai_maps_track_1.log" "$LOG_DIR/${RUN}_xai_maps_track_2.log")
GPU_LOG="$LOG_DIR/${RUN}_test_gpu.log"         # short test: memory.used of nvidia-smi
TITLE="XAI maps, run $RUN, $DESCRIPTION"
WATCH_PID=""
GPU_PID=""
TRACK_PIDS=()

row() { printf '  %-22s %-25s %s\n' "$1" "$2" "$3"; }
stop_start() { [ -n "$1" ] && echo "$1"; echo "Nothing was started."; exit 1; }
now() { TZ=Europe/Warsaw date '+%Y-%m-%d %H:%M:%S %Z'; }
log_line() { echo "=== $(now)  $2" >> "$1"; }  # log_line <log file> <text>

# xai_progress.py with the settings of this script: progress <command> [options]
PROGRESS_OPTIONS=(--recordings "$RECORDINGS" --audio-dir "$AUDIO_DIR" --output-dir "$OUTPUT_DIR"
  --models "${MODELS[@]}" --methods "${METHODS[@]}" --ig-steps "$IG_STEPS" --grid "$GRID"
  --mode "$MODE" --needed-gb "$NEEDED_GB" --refresh "$REFRESH_SECONDS" --started "$STARTED"
  --speech-variant "$SPEECH_VARIANT" --description "$DESCRIPTION" --command-text "$COMMAND_TEXT"
  --earlier-output-dir "$EARLIER_OUTPUT_DIR" --estimate-text "rough estimate")
progress() {
  local command=$1
  shift
  python "$SCRIPT_DIR/xai_progress.py" "$command" "${PROGRESS_OPTIONS[@]}" "$@"
}

summary() {  # the summary at the end: of the short test or of the long run
  if [ "$TEST" = yes ]; then
    progress test-summary --gpu-log "$GPU_LOG" --long-command-text "$LONG_COMMAND_TEXT"
  else
    progress summary
  fi
}

model_number() {  # place of the model in MODELS (1, 2, ...), for the lines "model x of 4"
  local index=0 name
  for name in "${MODELS[@]}"; do
    index=$((index + 1))
    [ "$name" = "$1" ] && echo "$index" && return
  done
}

run_track() {  # run_track <number> <models ...>: the models of one track, one after another
  local track=$1 log child="" running="" model code
  shift
  log=${TRACK_LOGS[$((track - 1))]}
  # stopped by the script (Ctrl+C): stop the explainer of this track too
  trap '[ -n "$child" ] && kill -TERM "$child" 2>/dev/null && wait "$child" 2>/dev/null
        [ -n "$running" ] && log_line "$log" "$running, end, stopped with Ctrl+C"; exit 130' TERM
  log_line "$log" "track $track started"  # the progress reads the lines from here on
  for model in "$@"; do
    progress todo --model "$model" || continue  # all maps of the model are there: not loaded
    running="model $(model_number "$model") of $COUNT: $model"
    log_line "$log" "$running, start"
    # in the background and then waited for, so that the trap above can stop it at once
    python -m main_study_explainer --model "$model" --method "${METHODS[@]}" \
      --background "$BACKGROUND" --ig-steps "$IG_STEPS" --grid "$GRID" --mode "$MODE" \
      --save-raw --recordings "$RECORDINGS" --audio-dir "$AUDIO_DIR" \
      --output-dir "$OUTPUT_DIR" --variant "$SPEECH_VARIANT" --raw-dir "$RAW_DIR" >> "$log" 2>&1 &
    child=$!
    wait "$child"
    code=$?
    child=""
    log_line "$log" "$running, end, exit code $code"
    running=""
  done
  log_line "$log" "track $track finished"
}

stop_watch() {  # stops the drawing of the progress
  if [ -n "$WATCH_PID" ]; then
    kill "$WATCH_PID" 2>/dev/null
    wait "$WATCH_PID" 2>/dev/null
    WATCH_PID=""
  fi
}

stop_gpu() {  # stops the measuring of the GPU memory (short test)
  if [ -n "$GPU_PID" ]; then
    kill "$GPU_PID" 2>/dev/null
    wait "$GPU_PID" 2>/dev/null
    GPU_PID=""
  fi
}

on_interrupt() {  # Ctrl+C: stop the progress, the GPU measuring and both tracks
  stop_watch
  stop_gpu
  if [ ${#TRACK_PIDS[@]} -gt 0 ]; then
    kill -TERM "${TRACK_PIDS[@]}" 2>/dev/null
    wait "${TRACK_PIDS[@]}" 2>/dev/null
  fi
  echo
  echo "Stopped with Ctrl+C. The finished maps are kept."
  echo "The same command continues the run: $COMMAND_TEXT"
  exit 130
}

release_lock() { rm -f "$LOCK_DIR/pid"; rmdir "$LOCK_DIR" 2>/dev/null; }

running_run() {  # prints "<run> <process>" of an XAI run that runs now (a live lock), or nothing
  local lock other
  for lock in "$LOG_DIR"/*_xai_maps.lock; do
    [ -d "$lock" ] || continue
    [ "$lock" = "$LOCK_DIR" ] && [ "${1:-}" = "others" ] && continue
    other=""
    for _ in 1 2 3; do  # the other start may be just writing its number
      other=$(cat "$lock/pid" 2>/dev/null)
      [ -n "$other" ] && break
      sleep 1
    done
    [ -n "$other" ] && [ "$other" != "$$" ] || continue
    # a lock left over from a run that did not end (e.g. the pod was restarted) is not counted
    if ps -p "$other" -o args= 2>/dev/null | grep -q run_xai_maps; then
      lock=$(basename "$lock")
      echo "${lock%%_*} $other"
      return
    fi
  done
}

refuse_if_running() {  # $1 = run and process of running_run
  local other_run=${1%% *} other_pid=${1##* }
  if [ "$other_run" = "$RUN" ]; then
    echo "Run $RUN is already running in another window (process $other_pid)."
    stop_start "Go to that window to see the progress."
  fi
  echo "Run $other_run is running in another window (process $other_pid)."
  echo "Only one XAI run at a time: start run $RUN when run $other_run is finished."
  stop_start ""
}

echo
echo "$TITLE"
echo

cd "$REPO_DIR" 2>/dev/null || stop_start "PROBLEM: the repo folder $REPO_DIR does not exist."
[ -f "$VENV/bin/activate" ] || stop_start "PROBLEM: the Python environment $VENV does not exist."
# shellcheck disable=SC1091
source "$VENV/bin/activate"
export PYTHONPATH=src
mkdir -p "$LOG_DIR"

# ---- One XAI run at a time (also not while run 03 or run 04 is running) ------------------------
OTHER=$(running_run)
[ -z "$OTHER" ] || refuse_if_running "$OTHER"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then  # a lock left over, or a start at the same moment
  OTHER=$(running_run)
  [ -z "$OTHER" ] || refuse_if_running "$OTHER"
fi
echo $$ > "$LOCK_DIR/pid.tmp" && mv "$LOCK_DIR/pid.tmp" "$LOCK_DIR/pid"
trap 'stop_gpu; release_lock' EXIT
trap on_interrupt INT
OTHER=$(running_run others)  # two runs started at the same moment: neither goes on
[ -z "$OTHER" ] || refuse_if_running "$OTHER"

# ---- Short test: a list with only the two test recordings --------------------------------------
if [ "$TEST" = yes ]; then
  awk -F, -v dataset="$TEST_DATASET" -v ids=" ${TEST_FILE_IDS[*]} " \
    'NR == 1 || ($1 == dataset && index(ids, " " $3 " "))' "$LIST" > "$RECORDINGS"
  if [ "$(($(wc -l < "$RECORDINGS") - 1))" -ne ${#TEST_FILE_IDS[@]} ]; then
    stop_start "PROBLEM: $LIST does not have all test recordings ${TEST_FILE_IDS[*]}."
  fi
fi

# ---- Checks ------------------------------------------------------------------------------------
echo "Checks"
VERSION=$(python -m main_study_explainer --version 2>&1)
VERSION_NUMBER=${VERSION#main-study-explainer }
if [ "$VERSION_NUMBER" = "$VERSION" ]; then
  row "explainer version" "does not start" PROBLEM
  stop_start "python -m main_study_explainer --version fails: $(echo "$VERSION" | tail -n 1)"
elif [ "$VERSION_NUMBER" != "$EXPLAINER_VERSION" ]; then
  row "explainer version" "$VERSION_NUMBER" PROBLEM
  stop_start "The explainer has version $VERSION_NUMBER, run $RUN needs $EXPLAINER_VERSION."
fi
row "explainer version" "$VERSION_NUMBER" OK
if [ "$(printf '%s\n' "${TRACK_1[@]}" "${TRACK_2[@]}" | sort)" != \
     "$(printf '%s\n' "${MODELS[@]}" | sort)" ]; then
  row "tracks" "not all models" PROBLEM
  stop_start "TRACK_1 and TRACK_2 together must have every model of MODELS exactly once."
fi
progress check || stop_start ""
echo

# ---- The two tracks, at the same time ----------------------------------------------------------
read -r DONE EXPECTED <<< "$(progress count)"
if [ "$DONE" -eq "$EXPECTED" ]; then  # everything is there: no model is loaded
  summary
  exit
fi
if [ "$TEST" = yes ]; then
  : > "$GPU_LOG"
  if command -v nvidia-smi > /dev/null; then  # one value every 2 s, until stop_gpu
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 >> "$GPU_LOG" 2>&1 &
    GPU_PID=$!
  fi
fi
run_track 1 "${TRACK_1[@]}" &
TRACK_PIDS=($!)
run_track 2 "${TRACK_2[@]}" &
TRACK_PIDS+=($!)
python "$SCRIPT_DIR/xai_progress.py" watch "${PROGRESS_OPTIONS[@]}" \
  --track "${TRACK_1[@]}" --track "${TRACK_2[@]}" \
  --track-log "${TRACK_LOGS[0]}" --track-log "${TRACK_LOGS[1]}" &
WATCH_PID=$!
wait "${TRACK_PIDS[@]}"  # until both tracks are finished (Ctrl+C: on_interrupt)
TRACK_PIDS=()
stop_watch
stop_gpu

# ---- Summary -----------------------------------------------------------------------------------
summary
