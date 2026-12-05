#!/usr/bin/env bash
# Starts a run: creates the branch autoresearch/TAG at the current commit and an
# empty results.tsv (header only).
#
# With AUTORESEARCH_RUN_DIR=DIR the branch is a git worktree at DIR, whose
# checkout leaves out experiments/, and results.tsv is created there; the main
# checkout is untouched. The installed shards in lib/ are copied there, so the
# run builds without network. DIR must not exist or must be an empty directory.
#
# Refuses, with a message on standard error and exit status 1, when TAG is
# empty or has characters other than A-Z a-z 0-9 . _ -, when the branch exists,
# when tracked files have uncommitted changes, when results.tsv already has
# data rows, or when DIR exists and is not an empty directory.
#
# Prints: started autoresearch/TAG on DEVICE
# or, with AUTORESEARCH_RUN_DIR: started autoresearch/TAG on DEVICE in DIR
#
# Usage: [AUTORESEARCH_RUN_DIR=DIR] scripts/start_run.sh TAG
set -uo pipefail
. "$(dirname "$0")/run_common.sh"
cd "$ROOT" || exit 1

TAG="${1:-}"

# 1. Check that the run can start.
case "$TAG" in
  '' | *[!A-Za-z0-9._-]*)
    echo "usage: scripts/start_run.sh TAG (letters, digits, '.', '_' and '-' only)" >&2
    exit 1
    ;;
esac
if git show-ref --verify --quiet "refs/heads/autoresearch/$TAG"; then
  echo "branch autoresearch/$TAG already exists" >&2
  exit 1
fi
if ! git diff --quiet HEAD; then
  echo "tracked files have uncommitted changes; commit or discard them first" >&2
  exit 1
fi
if [ "$(results_rows)" -gt 0 ]; then
  echo "results.tsv has rows from a previous run; move or delete it first" >&2
  exit 1
fi

DIR="${AUTORESEARCH_RUN_DIR:-}"
if [ -n "$DIR" ] && [ -e "$DIR" ]; then
  if [ ! -d "$DIR" ] || [ -n "$(ls -A "$DIR")" ]; then
    echo "$DIR exists and is not an empty directory" >&2
    exit 1
  fi
fi

# 2. Create the branch and the results file.
HEADER='commit\tval_bpb\tmemory_gb\tstatus\tdescription\n'
if [ -z "$DIR" ]; then
  git checkout -q -b "autoresearch/$TAG" || exit 1
  printf "$HEADER" > "$RESULTS"
  echo "started autoresearch/$TAG on $(detect_device)"
  exit 0
fi
mkdir -p "$DIR" || exit 1
DIR="$(cd "$DIR" && pwd)"
git worktree add -q --no-checkout -b "autoresearch/$TAG" "$DIR" || exit 1
git -C "$DIR" sparse-checkout set --no-cone '/*' '!/experiments/' || exit 1
git -C "$DIR" checkout -q -f "autoresearch/$TAG" || exit 1
if [ -d "$ROOT/lib" ]; then
  cp -R "$ROOT/lib" "$DIR/lib" || exit 1
fi
printf "$HEADER" > "$DIR/results.tsv"

# 3. Report.
echo "started autoresearch/$TAG on $(detect_device) in $DIR"
