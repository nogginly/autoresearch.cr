#!/usr/bin/env bash
# Builds bin/train for DEVICE and runs one experiment, stopping the run if it
# takes longer than EXPERIMENT_TIMEOUT seconds (default 900). Everything goes
# to stdout and stderr; on a timeout the last line is TIMEOUT.
#
# Usage: scripts/experiment.sh cuda|metal|blas > run.log 2>&1
# Exit status: the build's on a compile failure, bin/train's otherwise, 124 on a timeout.
set -uo pipefail

DEVICE="${1:-}"
LIMIT="${EXPERIMENT_TIMEOUT:-900}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

# 1. Build, with the CUDA device only for cuda.
case "$DEVICE" in
  cuda) make bin/train CUDA=1 || exit $? ;;
  metal | blas) make bin/train || exit $? ;;
  *)
    echo "usage: scripts/experiment.sh cuda|metal|blas" >&2
    exit 2
    ;;
esac

# 2. Run, with a watchdog that stops the run after LIMIT seconds.
bin/train --device "$DEVICE" &
train=$!
(
  sleep "$LIMIT"
  kill -TERM "$train"
) > /dev/null 2>&1 &
watchdog=$!
wait "$train"
status=$?

# 3. Stop the watchdog, or report that it stopped the run.
if kill -0 "$watchdog" 2> /dev/null; then
  pkill -P "$watchdog" 2> /dev/null
  kill "$watchdog" 2> /dev/null
  wait "$watchdog" 2> /dev/null
  exit "$status"
fi
echo
echo "TIMEOUT: bin/train ran longer than ${LIMIT}s and was stopped"
exit 124
