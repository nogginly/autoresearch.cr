#!/usr/bin/env bash
# Builds bin/train for DEVICE and runs one experiment, stopping the run if it
# takes longer than EXPERIMENT_TIMEOUT seconds (default 900).
#
# The full output, build and run, goes to LOG (default run.log), one step per
# line. Standard output gets only a short result:
#
#   status: ok | compile_error | crash | diverged | timeout
#   device: cuda | metal | blas
#   val_bpb: ...          (ok only)
#   peak_vram_mb: ...     (ok only)
#   log: LOG
#   followed, unless ok, by the log lines that explain the failure
#
# The same text is written to LOG.result. Without DEVICE, or with auto, the
# device comes from detect_device in scripts/run_common.sh.
#
# Usage: scripts/experiment.sh [cuda|metal|blas|auto] [LOG]
# Exit status: 0 when ok, 124 on a timeout, otherwise the build's or bin/train's.
set -uo pipefail

DEVICE="${1:-auto}"
LOG="${2:-run.log}"
LIMIT="${EXPERIMENT_TIMEOUT:-900}"
. "$(dirname "$0")/run_common.sh"

[ "$DEVICE" = auto ] && DEVICE="$(detect_device)"
case "$DEVICE" in
  cuda) BUILD=(make bin/train CUDA=1) ;;
  metal | blas) BUILD=(make bin/train) ;;
  *)
    echo "usage: scripts/experiment.sh [cuda|metal|blas|auto] [LOG]" >&2
    exit 2
    ;;
esac
case "$LOG" in
  /*) ;;
  *) LOG="$PWD/$LOG" ;;
esac
mkdir -p "$(dirname "$LOG")"
cd "$ROOT" || exit 1

# Prints the result for STATUS: the summary lines when ok, otherwise the lines
# around the last error, or the log's last lines when there is no error line.
report_body() {
  local status=$1
  echo "status: $status"
  echo "device: $DEVICE"
  if [ "$status" = ok ]; then
    grep "^val_bpb:\|^peak_vram_mb:" "$LOG"
    echo "log: $LOG"
    return
  fi
  echo "log: $LOG"
  local line
  line=$(grep -n "^Error\|Unhandled exception\|^TIMEOUT" "$LOG" | tail -n 1 | cut -d: -f1)
  if [ -n "$line" ]; then
    sed -n "$((line > 5 ? line - 5 : 1)),$((line + 15))p" "$LOG"
  else
    tail -n 10 "$LOG"
  fi
}

# Prints the result for STATUS and writes the same text to LOG.result.
report() {
  local text
  text=$(report_body "$1")
  printf '%s\n' "$text" | tee "$LOG.result"
}

# 1. Build, with the CUDA device only for cuda.
: > "$LOG"
if ! "${BUILD[@]}" >> "$LOG" 2>&1; then
  report compile_error
  exit 2
fi

# 2. Run, with a watchdog that stops the run after LIMIT seconds.
bin/train --device "$DEVICE" >> "$LOG" 2>&1 &
train=$!
(
  sleep "$LIMIT"
  kill -TERM "$train"
) > /dev/null 2>&1 &
watchdog=$!
wait "$train"
status=$?
timed_out=1
if kill -0 "$watchdog" 2> /dev/null; then
  timed_out=0
  pkill -P "$watchdog" 2> /dev/null
  kill "$watchdog" 2> /dev/null
  wait "$watchdog" 2> /dev/null
fi

# 3. Put each step on its own line: bin/train separates them with carriage returns.
tr '\r' '\n' < "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"

# 4. Report.
if [ "$timed_out" = 1 ]; then
  printf '\nTIMEOUT: bin/train ran longer than %ss and was stopped\n' "$LIMIT" >> "$LOG"
  report timeout
  exit 124
elif grep -q "^val_bpb:" "$LOG"; then
  report ok
  exit 0
elif grep -q "FAIL$" "$LOG"; then
  report diverged
else
  report crash
fi
exit $((status == 0 ? 1 : status))
