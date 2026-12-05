#!/usr/bin/env bash
# Starts an iteration: puts the branch back to the last kept state and shows
# where the run stands.
#
# Restores train.cr when it has uncommitted changes and resets the branch to
# the last keep commit when HEAD is elsewhere. Removes run.log, run.log.result
# and their .confirm counterparts.
#
# Prints:
#   branch: autoresearch/TAG
#   device: DEVICE
#   rows: N
#   best: VAL COMMIT        (or a note that this iteration is the baseline)
#   keep rule: any lower val_bpb, or confirm gains below KEEP_CONFIRM_BELOW by rerunning
#   repaired: what was restored, or none
# Exit status: 0, or 1 when the current branch is not an autoresearch/ branch.
#
# Usage: scripts/begin_iteration.sh
set -uo pipefail
. "$(dirname "$0")/run_common.sh"
cd "$ROOT" || exit 1

# 1. Check the branch.
branch="$(current_branch)"
case "$branch" in
  autoresearch/*) ;;
  *)
    echo "not on an autoresearch/ branch (see scripts/start_run.sh, scripts/resume_run.sh)" >&2
    exit 1
    ;;
esac

# 2. Repair.
repaired=""
if train_dirty; then
  git checkout -- train.cr
  repaired="restored train.cr"
fi
keep="$(last_keep_commit)"
if [ -n "$keep" ] && [ "$(git rev-parse HEAD)" != "$(git rev-parse "$keep")" ]; then
  git reset -q --hard "$keep" || exit 1
  repaired="${repaired:+$repaired, }reset to last keep $keep"
fi

# 3. Remove the previous iteration's log and result.
rm -f run.log run.log.result run.log.confirm run.log.confirm.result

# 4. Report.
best="$(best_keep)"
if [ -n "$best" ]; then
  best="${best#* } ${best%% *}"
else
  best="none — this iteration is the baseline: run train.cr unchanged"
fi
echo "branch: $branch"
echo "device: $(detect_device)"
echo "rows: $(results_rows)"
echo "best: $best"
if awk -v t="${KEEP_CONFIRM_BELOW:-0}" 'BEGIN { exit !(t + 0 > 0) }'; then
  echo "keep rule: confirm gains below $KEEP_CONFIRM_BELOW by rerunning"
else
  echo "keep rule: any lower val_bpb"
fi
echo "repaired: ${repaired:-none}"
