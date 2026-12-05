#!/usr/bin/env bash
# Resumes a run after an interruption: restores train.cr, checks out the run's
# branch and stops leftover training processes.
#
# The run is TAG when given, else the current branch when it is an
# autoresearch/ branch, else the autoresearch/ branch with the newest commit.
# results.tsv must exist with data rows; it is never recreated.
#
# Prints: resumed autoresearch/TAG on DEVICE: N rows, best VAL (COMMIT)
# with "best none" when there is no keep row, and a line before it when
# leftover bin/train processes were stopped.
# Exit status: 0 on success, 1 when no run is found, results.tsv is unusable, or
# the branch is checked out in another worktree (run it from there).
#
# Usage: scripts/resume_run.sh [TAG]
set -uo pipefail
. "$(dirname "$0")/run_common.sh"
cd "$ROOT" || exit 1

# 1. Find the run.
if [ -n "${1:-}" ]; then
  branch="autoresearch/${1#autoresearch/}"
  if ! git show-ref --verify --quiet "refs/heads/$branch"; then
    echo "no branch $branch" >&2
    exit 1
  fi
else
  branch="$(current_branch)"
  case "$branch" in
    autoresearch/*) ;;
    *)
      branch="$(git for-each-ref --sort=-committerdate --count=1 \
        --format='%(refname:short)' 'refs/heads/autoresearch/*')"
      ;;
  esac
  if [ -z "$branch" ]; then
    echo "no autoresearch/ branch found; start a run with scripts/start_run.sh TAG" >&2
    exit 1
  fi
fi

# 2. The branch may belong to a run worktree.
here="$(git rev-parse --show-toplevel)"
where="$(git worktree list --porcelain | awk -v b="refs/heads/$branch" '
  $1 == "worktree" { sub(/^worktree /, ""); d = $0 }
  $1 == "branch" && $2 == b { print d; exit }')"
if [ -n "$where" ] && [ "$where" != "$here" ]; then
  echo "$branch is checked out in $where; resume from there" >&2
  exit 1
fi

# 3. Drop a half-made edit and switch to the branch.
if train_dirty; then
  git checkout -- train.cr
fi
if [ "$(current_branch)" != "$branch" ]; then
  git checkout -q "$branch" || exit 1
fi

# 4. results.tsv is the run's record; it cannot be rebuilt.
rows="$(results_rows)"
if [ "$rows" -eq 0 ]; then
  echo "results.tsv is missing or has no rows; do not recreate it, ask the human" >&2
  exit 1
fi

# 5. Stop leftover training processes.
if pgrep -f "bin/train --device" > /dev/null 2>&1; then
  pkill -f "bin/train --device"
  echo "stopped leftover bin/train processes"
fi

# 6. Report.
best="$(best_keep)"
if [ -n "$best" ]; then
  best="best ${best#* } (${best%% *})"
else
  best="best none"
fi
echo "resumed $branch on $(detect_device): $rows rows, $best"
