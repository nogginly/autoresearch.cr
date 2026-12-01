# Shared by the scripts in scripts/; source it, do not run it.
#
#   . "$(dirname "$0")/run_common.sh"
#
# Sets ROOT to the repository root and RESULTS to ROOT/results.tsv, whose rows
# are tab separated: commit, val_bpb, memory_gb, status (keep|discard|crash),
# description. The first line is a header.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS="$ROOT/results.tsv"

# Prints the device to use: AUTORESEARCH_DEVICE when set, else metal on Apple
# silicon, cuda when an NVIDIA device exists, otherwise blas.
detect_device() {
  if [ -n "${AUTORESEARCH_DEVICE:-}" ]; then
    echo "$AUTORESEARCH_DEVICE"
  elif [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then
    echo metal
  elif [ -e /dev/nvidiactl ]; then
    echo cuda
  else
    echo blas
  fi
}

# Prints the number of data rows in results.tsv, 0 when it is missing.
results_rows() {
  if [ -f "$RESULTS" ]; then
    awk 'NR > 1 && NF > 0 { n++ } END { print n + 0 }' "$RESULTS"
  else
    echo 0
  fi
}

# Prints "COMMIT VAL_BPB" of the keep row with the lowest val_bpb, nothing when
# there is none.
best_keep() {
  [ -f "$RESULTS" ] || return 0
  awk -F'\t' 'NR > 1 && $4 == "keep" && (!found || $2 + 0 < best) {
    found = 1; best = $2 + 0; line = $1 " " $2
  } END { if (found) print line }' "$RESULTS"
}

# Prints the commit of the last keep row in file order, nothing when there is none.
last_keep_commit() {
  [ -f "$RESULTS" ] || return 0
  awk -F'\t' 'NR > 1 && $4 == "keep" { c = $1 } END { if (c != "") print c }' "$RESULTS"
}

# Succeeds when train.cr differs from HEAD, staged or not.
train_dirty() {
  ! git diff --quiet HEAD -- train.cr
}

# Prints the current branch name, empty when HEAD is detached.
current_branch() {
  git symbolic-ref --short -q HEAD || true
}
