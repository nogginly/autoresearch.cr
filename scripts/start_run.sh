#!/usr/bin/env bash
# Starts a run: creates the branch autoresearch/TAG at the current commit and an
# empty results.tsv (header only).
#
# Refuses, with a message on standard error and exit status 1, when TAG is
# empty or has characters other than A-Z a-z 0-9 . _ -, when the branch exists,
# when tracked files have uncommitted changes, or when results.tsv already has
# data rows.
#
# Prints: started autoresearch/TAG on DEVICE
#
# Usage: scripts/start_run.sh TAG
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

# 2. Create the branch and the results file.
git checkout -q -b "autoresearch/$TAG" || exit 1
printf 'commit\tval_bpb\tmemory_gb\tstatus\tdescription\n' > "$RESULTS"

# 3. Report.
echo "started autoresearch/$TAG on $(detect_device)"
