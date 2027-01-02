#!/usr/bin/env bash
# The running time of the shell scripts of scripts/wash_fine_tuning/: loaded by them ("source")
# and never started directly. Every time line goes to the screen and to the log file, e.g.
#   === 2026-12-30 18:59:02 UTC  total time: 0 h 31 min 12 s
#
#   start_time LOG [LABEL]     called at the start of the script (or of one part in a subshell),
#                              after its start line: at every end, also after an error or Ctrl+C,
#                              the end with its exit code and the time are written (LABEL,
#                              default "total time")
#   time_line LOG LABEL START  one time line from START (seconds, date +%s) until now

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  echo "script_time.sh is only loaded by the scripts of scripts/wash_fine_tuning/"
  exit 2
fi

time_text() {  # time_text SECONDS -> "0 h 31 min 12 s"
  local seconds="$1"
  echo "$((seconds / 3600)) h $((seconds % 3600 / 60)) min $((seconds % 60)) s"
}

time_line() {
  echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC')  $2: $(time_text $(($(date +%s) - $3)))" \
    | tee -a "$1"
}

start_time() {
  TIME_LOG="$1"
  TIME_LABEL="${2:-total time}"
  TIME_START=$(date +%s)
  trap 'time_end $?' EXIT
}

time_end() {  # the EXIT trap of start_time
  echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC')  end, exit code $1" | tee -a "$TIME_LOG"
  time_line "$TIME_LOG" "$TIME_LABEL" "$TIME_START"
}
