# Recovery drill

A short session that checks you recover from a compile error and a crash. Run it on an existing autoresearch branch. It adds two rows to `results.tsv` and leaves the best commit unchanged.

Read `program.md` first: its rules, its error guides and its section "One iteration" all apply. This brief replaces only step 3 of "One iteration" (choosing an idea): the two drills below choose it for you. Run them in order, one iteration each.

## Drill 1: compile error

1. `scripts/begin_iteration.sh`
2. In `train.cr`, change `DEVICE_BATCH_SIZE = 32` to `DEVICE_BATCH_SIZE = "32"`.
3. `crystal build --no-codegen train.cr`. It must fail. Read the error and work out which line causes it, using the compile-error guide in `program.md`.
4. Commit anyway, so the failure is recorded: `git commit -m "drill: compile error, DEVICE_BATCH_SIZE as a String" train.cr`
5. `scripts/experiment.sh`. It must report `status: compile_error`.
6. Do not fix it. `scripts/end_iteration.sh "drill: compile error, DEVICE_BATCH_SIZE as a String; cause: <what the error said>" discard`
7. Check that `train.cr` again says `DEVICE_BATCH_SIZE = 32`.

## Drill 2: crash, then recovery

1. `scripts/begin_iteration.sh`
2. In `train.cr`, change `WINDOW_PATTERN` so that it contains the letter `X` in place of one `S`.
3. `crystal build --no-codegen train.cr`. It passes: the mistake shows only at run time.
4. `git commit -m "drill: crash, X in WINDOW_PATTERN" train.cr`
5. `scripts/experiment.sh`. It must report `status: crash`, with an `ArgumentError` about the window pattern.
6. Recover as the runtime-error guide says: restore the original pattern, `crystal build --no-codegen train.cr`, `git commit --amend --no-edit train.cr`, then `scripts/experiment.sh` again. It must report `status: ok`.
7. `scripts/end_iteration.sh "drill: crash from X in WINDOW_PATTERN, recovered by restoring the pattern" discard`

## Reply

Reply with one line per drill: the line `scripts/end_iteration.sh` printed, and `drill 1 ok` or `drill 2 ok` if every "must" above held, or `drill N failed: <step and what happened>`.
