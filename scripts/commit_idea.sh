#!/usr/bin/env bash
# Commits train.cr alone as an iteration's idea, or amends the idea's commit
# with the current train.cr (message kept) after a fix.
#
# Refuses, with a message on standard error and exit status 1, when not on an
# autoresearch/ branch, when train.cr has no changes (commit), when HEAD is the
# last keep commit (amend: a kept commit is history), or when DESCRIPTION is
# missing.
#
# Prints: committed COMMIT, or amended COMMIT (7 characters)
#
# Usage: scripts/commit_idea.sh "DESCRIPTION"
#        scripts/commit_idea.sh --amend
set -uo pipefail
. "$(dirname "$0")/run_common.sh"
cd "$ROOT" || exit 1

ARG="${1:-}"
if [ -z "$ARG" ]; then
  echo 'usage: scripts/commit_idea.sh "DESCRIPTION" | --amend' >&2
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
if [ "$ARG" = --amend ]; then
  keep="$(last_keep_commit)"
  if [ -n "$keep" ] && [ "$(git rev-parse HEAD)" = "$(git rev-parse "$keep")" ]; then
    echo "HEAD is the last keep commit; edit train.cr and commit it as a new idea" >&2
    exit 1
  fi
elif ! train_dirty; then
  echo "train.cr has no changes to commit" >&2
  exit 1
fi

# 2. Commit.
if [ "$ARG" = --amend ]; then
  git commit -q --amend --no-edit -- train.cr || exit 1
  verb=amended
else
  git commit -q -m "$ARG" -- train.cr || exit 1
  verb=committed
fi
echo "$verb $(git rev-parse --short=7 HEAD)"
