#!/usr/bin/env bash
# Ends an iteration: records the outcome of the last experiment.sh run in
# results.tsv and drops the iteration's commit unless it is kept.
#
# The outcome is read from LOG.result (LOG defaults to run.log). Status ok
# gives val_bpb and memory_gb (peak_vram_mb / 1024); any other status, or a
# missing LOG.result (the idea never ran), is a crash with 0.000000 and 0.0. The row's status is:
#   crash    for a crash
#   the optional second argument (keep|discard), when given
#   keep     when there is no keep row yet (the baseline) or val_bpb is
#            strictly lower than the best keep row's
#   discard  otherwise
# With KEEP_CONFIRM_BELOW=GAIN (a val_bpb gain such as 0.0005; unset, empty or 0
# turns it off), a keep decided by that rule alone (not the baseline, not a
# given choice) whose gain over the best keep row is below GAIN is confirmed by
# one more run of experiment.sh on the same commit, which costs one extra
# training run. It stays a keep only when the rerun is ok and also strictly
# lower than the best; the row then records the mean val_bpb of the two runs
# and the larger memory_gb. Otherwise it is a discard with the first run's
# numbers and " (unconfirmed: rerun VAL)" appended to the description.
# The commit is reset with git reset --hard HEAD~1 on discard and crash, but
# only when a keep row exists and HEAD is not its commit.
#
# Prints: STATUS COMMIT VAL, for example "keep a1b2c3d 1.371200"
# Exit status: 0, or 1 when not on an autoresearch/ branch or train.cr has
# uncommitted changes.
#
# Usage: scripts/end_iteration.sh DESCRIPTION [keep|discard] [LOG]
set -uo pipefail
DESCRIPTION="${1:-}"
CHOICE=""
case "${2:-}" in
  keep | discard)
    CHOICE="$2"
    LOG="${3:-run.log}"
    ;;
  *) LOG="${2:-run.log}" ;;
esac
case "$LOG" in
  /*) ;;
  *) LOG="$PWD/$LOG" ;;
esac
. "$(dirname "$0")/run_common.sh"
cd "$ROOT" || exit 1

if [ -z "$DESCRIPTION" ]; then
  echo "usage: scripts/end_iteration.sh DESCRIPTION [keep|discard] [LOG]" >&2
  exit 1
fi

# 1. Check the state.
case "$(current_branch)" in
  autoresearch/*) ;;
  *)
    echo "not on an autoresearch/ branch" >&2
    exit 1
    ;;
esac
if train_dirty; then
  echo "train.cr has uncommitted changes; commit or discard the edit first" >&2
  exit 1
fi

# 2. Outcome.
status=crash
if [ -f "$LOG.result" ]; then
  status="$(sed -n 's/^status: *//p' "$LOG.result" | head -n 1)"
fi
if [ "$status" = ok ]; then
  val="$(sed -n 's/^val_bpb: *//p' "$LOG.result" | head -n 1)"
  mb="$(sed -n 's/^peak_vram_mb: *//p' "$LOG.result" | head -n 1)"
  val="$(awk -v v="$val" 'BEGIN { printf "%.6f", v }')"
  mem="$(awk -v m="$mb" 'BEGIN { printf "%.1f", m / 1024 }')"
else
  status=crash
  val="0.000000"
  mem="0.0"
fi

# 3. Decision.
if [ "$status" = crash ]; then
  decision=crash
elif [ -n "$CHOICE" ]; then
  decision="$CHOICE"
else
  best="$(best_keep)"
  if [ -z "$best" ]; then
    decision=keep
  elif awk -v v="$val" -v b="${best#* }" 'BEGIN { exit !(v + 0 < b + 0) }'; then
    decision=keep
    gain="$(awk -v v="$val" -v b="${best#* }" 'BEGIN { printf "%.6f", b - v }')"
    if awk -v g="$gain" -v t="${KEEP_CONFIRM_BELOW:-0}" 'BEGIN { exit !(t + 0 > 0 && g + 0 < t + 0) }'; then
      rm -f "$LOG.confirm.result"
      "$(dirname "$0")/experiment.sh" auto "$LOG.confirm" > /dev/null 2>&1
      rstatus="$(sed -n 's/^status: *//p' "$LOG.confirm.result" 2>/dev/null | head -n 1)"
      rval=""
      if [ "$rstatus" = ok ]; then
        rval="$(sed -n 's/^val_bpb: *//p' "$LOG.confirm.result" | head -n 1)"
        rval="$(awk -v v="$rval" 'BEGIN { printf "%.6f", v }')"
      fi
      if [ -n "$rval" ] && awk -v v="$rval" -v b="${best#* }" 'BEGIN { exit !(v + 0 < b + 0) }'; then
        rmb="$(sed -n 's/^peak_vram_mb: *//p' "$LOG.confirm.result" | head -n 1)"
        val="$(awk -v a="$val" -v b="$rval" 'BEGIN { printf "%.6f", (a + b) / 2 }')"
        mem="$(awk -v m="$mem" -v r="$rmb" 'BEGIN { r /= 1024; printf "%.1f", (r > m ? r : m) }')"
      else
        decision=discard
        DESCRIPTION="$DESCRIPTION (unconfirmed: rerun ${rval:-crash})"
      fi
    fi
  else
    decision=discard
  fi
fi

# 4. Record.
commit="$(git rev-parse --short=7 HEAD)"
description="$(printf '%s' "$DESCRIPTION" | tr '\t\n\r' '   ')"
printf '%s\t%s\t%s\t%s\t%s\n' "$commit" "$val" "$mem" "$decision" "$description" >> "$RESULTS"

# 5. Drop the commit unless it is kept.
if [ "$decision" != keep ]; then
  keep="$(last_keep_commit)"
  if [ -n "$keep" ] && [ "$(git rev-parse HEAD)" != "$(git rev-parse "$keep")" ]; then
    git reset -q --hard HEAD~1 || exit 1
  fi
fi

# 6. Report.
echo "$decision $commit $val"
