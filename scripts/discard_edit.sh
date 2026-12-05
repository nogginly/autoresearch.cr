#!/usr/bin/env bash
# Drops an uncommitted edit of train.cr by restoring it to HEAD.
#
# Prints: restored train.cr, or train.cr unchanged
# Exit status: 0, or 1 when not on an autoresearch/ branch.
#
# Usage: scripts/discard_edit.sh
set -uo pipefail
. "$(dirname "$0")/run_common.sh"
cd "$ROOT" || exit 1

case "$(current_branch)" in
  autoresearch/*) ;;
  *)
    echo "not on an autoresearch/ branch" >&2
    exit 1
    ;;
esac
if train_dirty; then
  git checkout -- train.cr || exit 1
  echo "restored train.cr"
else
  echo "train.cr unchanged"
fi
