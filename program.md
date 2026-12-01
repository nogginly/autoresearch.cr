# autoresearch

This is an experiment to have the LLM do its own research, in Crystal, on the tensomite library.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date and the machine (e.g. `nov28-gb10`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from the current commit.
3. **Pick the device** for this machine and use it for every run: `cuda` on an NVIDIA GPU (Linux), `metal` on Apple silicon. `blas` (the CPU) also works but trains about 20 times fewer steps and takes over an hour to evaluate; it is for checking, not for experiments.
4. **Verify data exists**: Check that `~/.cache/autoresearch.cr/` (or `$AUTORESEARCH_CACHE`) contains `tokenizer/` and `tokens/`. If not, tell the human to run `bin/prepare`. (`bin/train` also stops with a list of what is missing.)
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good, naming the tag, the branch and the device.

Once you get confirmation, kick off the experimentation. Setup does not read the code: each iteration does that for itself (see "The experiment loop").

The in-scope files, which every iteration reads:
- `README.md` — repository context.
- `src/autoresearch/` — fixed constants (`constants.cr`), tokenizer, dataloader, evaluation (`evaluate.cr`). Do not modify.
- `train.cr` — the file you modify. Model architecture, optimizer, training loop.
- The tensomite cheat-sheet at the end of this file. The library's full guide is `lib/tensomite/GUIDE.md`; its source is under `lib/tensomite/src/`.

## Resuming a run

A session can end before the run does: it runs out of context, the human aborts it, or the machine restarts. A new session then resumes the same run, because the run's state is all on disk: the branch holds the kept commits and `results.tsv` holds every result. Resume instead of setting up:

1. **Find the run.** If the current branch (`git branch --show-current`) starts with `autoresearch/`, that is the run. Otherwise list the runs, newest first: `git for-each-ref --sort=-committerdate --format='%(refname:short) %(committerdate:relative)' 'refs/heads/autoresearch/'`. If the human named one, use it; if one is clearly the latest, use that; if it is unclear, ask.
2. **Check it out** (`git checkout autoresearch/<tag>`), if it is not the current branch. If `git` refuses because `train.cr` has changes, those are from an iteration that was cut short: `git checkout train.cr`, then check out the branch.
3. **Check `results.tsv`.** It must exist and have rows; it is untracked, so it is not on the branch. If it is missing or empty, stop and ask the human: do not recreate it, or the run starts over from a new baseline.
4. **Stop a leftover run.** If `pgrep -f "bin/train --device"` finds a process, it belongs to the session that ended and its result will never be recorded: `pkill -f "bin/train --device"`.
5. **Pick the device** as in Setup.
6. **Report and go.** Tell the human in one line what is resumed: the branch, how many rows `results.tsv` has, and the best `val_bpb` (the lowest `keep` row). Then start the loop at once, without waiting for confirmation. The next iteration repairs any git state the old session left behind (see "One iteration", step 1).

## Experimentation

Each experiment runs on a single device. The training program runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup, the first ten steps and evaluation). Each experiment is built, then run, by one command, `scripts/experiment.sh DEVICE`, which returns when the run is over.

**What you CAN do:**
- Modify `train.cr` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify anything under `src/`, `tools/`, `scripts/` or `lib/`, or the `Makefile`, `shard.yml` or `shard.lock`. They hold the fixed evaluation, data loading, tokenizer, training constants (time budget, sequence length, etc.) and the library.
- Add dependencies. You can only use the Crystal standard library and tensomite.
- Modify the evaluation harness. `Autoresearch.evaluate_bpb` in `src/autoresearch/evaluate.cr` is the ground truth metric.
- Run `make spec`. The specs check the baseline `train.cr` against the PyTorch original; your branch is meant to diverge from it.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code compiles, runs without crashing and finishes within the time budget.

**Speed counts.** On this library a step takes a few hundred milliseconds, so the budget buys about 700–1,000 optimizer steps. A change that makes each step faster buys more steps, and that can be worth as much as a better model.

**Memory** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically. No single tensor may exceed 2³¹ − 1 elements (8 GiB); the logits, `[DEVICE_BATCH_SIZE × 512, 8192]`, are the largest.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training program as is.

## Output format

Once the program finishes it prints a summary like this:

```
---
val_bpb:          1.375826
training_seconds: 300.0
total_seconds:    407.0
peak_vram_mb:     4049.2
mfu_percent:      0.20
total_tokens_M:   16.7
num_steps:        1017
num_params_M:     11.5
depth:            4
profile:          small
device:           cuda
```

That is the baseline on a GB10. The program is configured to always stop after 5 minutes, so depending on the computing platform the numbers will differ: val_bpb is only comparable between runs on the same machine. You can extract the key metric from the log file:

```
grep "^val_bpb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes and compile failures
3. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	1.375826	4.0	keep	baseline
b2c3d4e	1.371200	4.0	keep	increase MATRIX_LR to 0.05
c3d4e5f	1.380000	4.0	discard	switch to GELU activation
d4e5f6g	0.000000	0.0	crash	double DEVICE_BATCH_SIZE to 512 (logits over 8 GiB)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/nov28-gb10`). Each iteration — one idea, tried and judged — runs in its own **sub-agent**, so that the code, the logs and the reasoning of one iteration never fill the context of the session that keeps the loop going. Each iteration in turn hands the build and the run to a sub-agent of its own, so the run's log never reaches the agent that is thinking. You, the agent the human set up the run with, are the **loop agent**; the sub-agents are **iteration agents**, and theirs are **run agents**.

```mermaid
flowchart LR
    L["Loop agent"] -->|"brief: one iteration, DEVICE"| I["Iteration agent:<br/>read, edit, check, commit,<br/>log, keep or discard"]
    I -->|"one line"| L
    I -->|"brief: one run, DEVICE"| R["Run agent:<br/>build, train, evaluate,<br/>read the log"]
    R -->|"a few lines"| I
    I -.->|"results.tsv, git"| S[("the record")]
```

### The loop agent

Your context has to last the whole run, so read only "Setup", "Resuming a run" and "The experiment loop" up to "One iteration". The rest of this file is for iteration and run agents, which read it themselves.

LOOP FOREVER:

1. Start an iteration agent **in isolation**, without your conversation's history, and give it this brief, with `DEVICE` replaced by the run's device:

   > Read `program.md` in the repository's root and carry out one iteration, as its section "One iteration" says. The device is DEVICE. Reply with only the one line that section asks for.

2. Wait for its reply, one line, and keep nothing else from it.
3. If the last three replies all start with `blocked`, stop and tell the human what they say: something outside `train.cr` is broken (the GPU, the data, the toolchain) and more iterations will not fix it. Otherwise go back to 1.

If your harness cannot start sub-agents, carry out "One iteration" yourself, again and again.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. The loop runs until the human interrupts you, or three iterations in a row are blocked, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes about 8 minutes then you can run approx 7/hour, for a total of about 60 over the duration of the average human sleep. The user then wakes up to experimental results, all completed while they slept!

### One iteration

You are an iteration agent: you try one idea and judge it. `results.tsv` and the git history are your memory of every earlier iteration; you have no other.

1. **Check the git state.** Run `git status --short` and `git log --oneline -1`. If `train.cr` has uncommitted changes, an earlier iteration was cut short: `git checkout train.cr`. If `results.tsv` has a `keep` row and the current commit is not the last `keep` row's commit, `git reset --hard <that commit>`.
2. **Read** `results.tsv`, the in-scope files listed under "Setup", and the rest of this file. The best `val_bpb` so far is the lowest of the `keep` rows.
3. **Choose an idea.** If `results.tsv` has no rows, this is the first iteration: run the baseline as it is, with no edit, and skip to step 6. Otherwise pick an idea that `results.tsv` shows has not been tried, or that builds on a near-miss. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes.
4. **Edit `train.cr`** with the idea, then type-check it: `crystal build --no-codegen train.cr` (about 2 seconds; prints nothing if it is fine). Fix compile errors now, before the release build. See "Compile errors".
5. **git commit** `train.cr` alone, with the idea as the message.
6. **Run it** through a run agent, started **in isolation** with the brief under "One run", `DEVICE` replaced by the device. It takes 7–9 minutes and replies with the result, or with the lines that explain a failure. If your harness cannot nest sub-agents, carry out "One run" yourself.
7. **Read the reply.** `ok` gives `val_bpb` and `peak_vram_mb`. Any other status means the build failed or the run crashed, diverged or timed out, and the reply holds the error: attempt a fix, amend the commit, and run again. If the error lines are not enough, read more of `run.log` yourself, never the whole file: `tr '\r' '\n' < run.log | tail -n 100`, or `grep`. If you can't get things to work after more than a few attempts, give up: the status is `crash`.
8. **Record the results** in `results.tsv` (NOTE: do not commit the results.tsv file, leave it untracked by git).
9. **Keep or discard.** The baseline is always `keep`. Otherwise, if val_bpb improved (lower than the best so far), the status is `keep`: leave the commit, which advances the branch. If it is equal or worse, the status is `discard`: `git reset --hard HEAD~1`. After a `crash`, also reset.
10. **Reply** with one line and nothing else: `<status> <commit> <val_bpb>`, for example `keep a1b2c3d 1.371200` or `crash d4e5f6g 0.000000`. If something outside `train.cr` stopped you — no GPU, missing data, a broken toolchain, a `git` error — reply `blocked <reason in under ten words>` instead, without recording a row.

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that later iterations build on what worked. If the record shows the branch stuck, an iteration may rewind to an earlier `keep` commit, but this should be done very very sparingly (if ever).

### One run

The brief for a run agent, with `DEVICE` replaced by the device:

> In the repository's root, run `scripts/experiment.sh DEVICE > run.log 2>&1` and wait for it to finish; it can take up to 16 minutes. Do not edit any file, run git, or read all of `run.log`. Then run `grep "^val_bpb:\|^peak_vram_mb:" run.log`. If it prints both, reply with one line, `ok <val_bpb> <peak_vram_mb>`, and nothing else. Otherwise run `tr '\r' '\n' < run.log | tail -n 50` (the step lines are joined by carriage returns, so a plain `tail` returns them all as one huge line). Reply with a first line naming the first status that applies — `timeout` if the last line starts with `TIMEOUT`, `diverged` if the last step line is followed by `FAIL`, `compile_error` if it shows a Crystal `Error:` and no `step` lines, `crash` otherwise — then the lines that explain it: the `Error:` or `Unhandled exception:` line and up to 15 lines around it, or the `TIMEOUT` line. Nothing else.

**Timeout**: `scripts/experiment.sh` stops a run that exceeds 15 minutes and ends the log with `TIMEOUT`; treat it as a failure (discard and revert, status `crash`).

**Crashes**: If a run crashes (out of memory, a shape error, a bug, etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a wrong shape), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on. `FAIL` after the last step line means the loss went to NaN or above 100: the run diverged, so treat it as a crash.

## Compile errors

Crystal checks types when it compiles, so many mistakes surface as compile errors, not crashes. They are cheap: the type-check takes seconds. A compile error looks like this:

```
Showing last frame. Use --error-trace for full trace.

In lib/tensomite/src/tensomite/module.cr:129:33

 129 | Tensomite.scope(name) { forward(*args, **options) }
                               ^------
Error: wrong number of arguments for 'CausalSelfAttention#forward' (given 5, expected 6)
```

- The `Error:` line says what is wrong. Read it first.
- The frame shown is the last one, and it is often inside `lib/` rather than `train.cr`: modules are called through `Module#call`, which forwards to your `forward`. Add `--error-trace` to see every frame, `crystal build --no-codegen --error-trace train.cr`, and look for the `In train.cr:LINE` that leads there.
- Common causes:
  - **Integer overflow.** `Int32 * Int64` is an `Int32` in Crystal and raises `OverflowError` at run time if it overflows; write `100.0 * x` or `x.to_i64` when mixing.
  - **Nilable values.** A variable that may be `nil` (`Tensor?`) must be checked first: `if t = maybe; ...; end`, or `maybe.try { |t| ... }`.
  - **Integer and float division.** `/` on two `Int32` gives a `Float64`; `//` gives an `Int32`.
  - **Numbers go on the right** of a tensor operator: `x * 2.0`, never `2.0 * x`.

## Runtime errors

A crash prints `Unhandled exception: MESSAGE (CLASS)` and a backtrace. Release builds inline code, so the backtrace's line numbers are approximate; the message is the reliable part:

```
Unhandled exception: slice 0...1000 out of range for axis 1 of [16384, 256] (Tensomite::ShapeError)
  from lib/tensomite/src/tensomite/tensor.cr:120:24 in 'forward'
  from train.cr:301:11 in 'forward'
```

| Class | Means |
|---|---|
| `Tensomite::ShapeError` | shapes that don't fit (broadcast, matmul, reshape, slice), raised where the op is written |
| `Tensomite::DTypeError` | `F32` and `I32` mixed; there is no automatic conversion |
| `Tensomite::ExecutionError` | a failure while the graph runs, such as an index out of range |
| `Tensomite::DeviceError` | the device failed, such as CUDA's `CUDA_ERROR_OUT_OF_MEMORY`: make the model or batch smaller |
| `OverflowError` | integer arithmetic overflowed (see above) |

## Tensomite cheat-sheet

`train.cr` does `include Tensomite`, so `Tensor`, `Linear` and the rest need no prefix.

**Tensors are lazy.** An op records a node; nothing is computed until `Tensor.realize`, `to_a` or an optimizer step needs it. Shape errors still appear at once. Tensors never change in place: every op, and `optimizer.step`, returns new tensors. Only `F32` (floats) and `I32` (token ids) exist.

| Need | Tensomite |
|---|---|
| Create | `Tensor.from(array, shape, device)`, `Tensor.zeros(shape, device: d)`, `Tensor.full(shape, value, device: d)`, `Tensor.scalar(v, DType::F32, d)` |
| Elementwise | `+ - * /` (tensor or number on the right), unary `-`, `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `square`, `maximum(t)`, `greater_equal(t)` (1 or 0) |
| Activations | `relu`, `gelu` (tanh approximation), `silu`, `sigmoid`, `swiglu(up)` |
| Reductions | `sum(axis, keepdims)`, `mean(axis, keepdims)`, `max(axis, keepdims)`; no axis reduces everything |
| Views | `reshape(shape)`, `transpose(i = -2, j = -1)`, `permute(axes)`, `slice(axis, start, stop)`, `expand(shape)`, `contiguous` |
| Joining | `Tensor.cat(list, axis)`, `Tensor.stack(list, axis)`, `unbind(axis)` |
| Products | `a.matmul(b)` on `[..., m, k]` × `[..., k, n]`, leading axes broadcast; `a.matmul(b, bias)` |
| Normalising | `rmsnorm(eps)`, `rmsnorm(weight, eps)`, `layernorm(weight, bias, eps)`, `softmax(axis)`, `softmax(scale: s, mask: m)` (fused attention softmax), `log_softmax(axis)` |
| Attention pieces | `rope(cos, sin)` (tensomite adds `rotate_half(x) · sin`; `train.cr` passes `−sin` to match PyTorch), `Tensor.causal_mask(rows, cols, device)` |
| Loss | `logits.cross_entropy(targets, reduction: :mean, ignore_index: -1)` on `[n, classes]` and `[n]` |
| Gradients | `Tensomite.grad(loss, values)` returns one gradient per tensor in `values`; call it before reading the loss |
| Running | `Tensor.realize(list, release: true)` computes them together and frees the intermediates; `t.to_a(Float32)` reads values; `t.detach` cuts the history |

**Modules.** A model is a `Tensomite::Module` subclass built with a `Builder`: `build.linear(in, out, bias: false)`, `build.embedding(count, width)`, `build.parameter(shape, decay: false)`. Call a child as `child.call(args...)`, which runs its `forward`. Weights are `[in, out]` (PyTorch's transpose). Fill a weight with `fill(param, Init.uniform(bound) | Init.normal(std) | Init.constant(v), rng)`, as `init_weights` does.

**Not in tensomite:** `abs`, `sign`, `clamp`, `where`, `minimum`, `pow` on tensors, `sin`/`cos` on tensors, in-place ops, mixed precision (no BF16 or F16 compute). Compose them: `x.maximum(-x)` is `abs`, `-((-x).maximum(-y))` is `minimum`, `mask * a + (mask * -1.0 + 1.0) * b` is `where`.

**The training step** in `main` accumulates `grad_accum_steps` micro-batches (`TOTAL_BATCH_SIZE / (DEVICE_BATCH_SIZE × 512)`; it must divide evenly), steps the optimizer, writes the new values back into the parameters, then calls `GC.collect`. That collect returns the step's buffers to the device's pool; without it memory grows until the run fails.
