# autoresearch

This is an experiment to have the LLM do its own research, in Crystal, on the tensomite library.

## Scripts

Everything that follows a rule is done by a script; you do what needs judgement. Run them from the repository's root. They need no output redirection: each prints a few lines and writes anything longer to a file.

| Script | Does | Prints |
|---|---|---|
| `scripts/start_run.sh TAG` | creates the branch `autoresearch/TAG` and an empty `results.tsv`; with `AUTORESEARCH_RUN_DIR=DIR`, in its own folder `DIR` | `started autoresearch/TAG on DEVICE` (and `in DIR`) |
| `scripts/resume_run.sh [TAG]` | finds the run, checks it out, checks `results.tsv`, stops a leftover `bin/train` | `resumed …: N rows, best VAL (COMMIT)` |
| `scripts/begin_iteration.sh` | repairs what a cut-short iteration left behind, finds the best result | the branch, device, rows, best, and what it repaired |
| `scripts/commit_idea.sh "DESCRIPTION"` | commits `train.cr` alone with the idea as the message; with `--amend`, amends that commit with the current `train.cr` | `committed COMMIT` or `amended COMMIT` |
| `scripts/discard_edit.sh` | drops the uncommitted edit of `train.cr` | `restored train.cr` or `train.cr unchanged` |
| `scripts/experiment.sh` | builds `bin/train` and runs it on this machine's device, stopping it after 15 minutes | a status, and `val_bpb` and memory or the lines that explain a failure |
| `scripts/end_iteration.sh "DESCRIPTION" [keep\|discard]` | records the result in `results.tsv`, keeps the commit or resets it | `STATUS COMMIT VAL_BPB` |

The device is detected: `cuda` on an NVIDIA GPU, `metal` on Apple silicon, otherwise `blas` (the CPU, about 20 times slower; for checking, not experiments). A script that cannot do its job prints why and exits non-zero.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date and the machine (e.g. `dec1-gb10`).
2. **Start the run**: `scripts/start_run.sh <tag>`. If it refuses — the branch exists, the tree has changes, or `results.tsv` holds a previous run — tell the human what it says.
3. **Confirm and go**: Confirm setup looks good, quoting the script's line.

The human may instead start the run in its own folder, with `AUTORESEARCH_RUN_DIR=<dir> scripts/start_run.sh <tag>` from the main checkout, and then start you inside `<dir>`. That folder has no `experiments/`, and the run is already started: when `results.tsv` there has a header and no rows, skip setup and go straight to the loop; the first iteration is the baseline.

Once you get confirmation, kick off the experimentation. Setup does not read the code: each iteration does that for itself (see "The experiment loop").

The in-scope files, which every iteration reads:
- `README.md` — repository context.
- `src/autoresearch/` — fixed constants (`constants.cr`), tokenizer, dataloader, evaluation (`evaluate.cr`). Do not modify.
- `train.cr` — the file you modify. Model architecture, optimizer, training loop.
- The tensomite cheat-sheet at the end of this file. The library's full guide is `lib/tensomite/GUIDE.md`; its source is under `lib/tensomite/src/`.

## Resuming a run

A session can end before the run does: it runs out of context, the human aborts it, or the machine restarts. A new session then resumes the same run, because the run's state is all on disk: the branch holds the kept commits and `results.tsv` holds every result. Resume instead of setting up (a run in its own folder resumes from inside that folder; `scripts/resume_run.sh` names the folder when you are elsewhere):

1. **Resume**: `scripts/resume_run.sh`, or `scripts/resume_run.sh <tag>` if the human named the run.
2. If it refuses, tell the human what it says and wait. Above all, do not recreate a missing `results.tsv`: the run would start over from a new baseline.
3. Otherwise tell the human its line and start the loop at once, without waiting for confirmation.

## Experimentation

Each experiment runs on a single device. The training program runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup, the first ten steps and evaluation).

**What you CAN do:**
- Modify `train.cr` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify anything under `src/`, `tools/`, `scripts/` or `lib/`, or the `Makefile`, `shard.yml` or `shard.lock`. They hold the fixed evaluation, data loading, tokenizer, training constants (time budget, sequence length, etc.), these scripts and the library.
- Edit `results.tsv` by hand. `scripts/end_iteration.sh` writes it.
- Add dependencies. You can only use the Crystal standard library and tensomite.
- Modify the evaluation harness. `Autoresearch.evaluate_bpb` in `src/autoresearch/evaluate.cr` is the ground truth metric.
- Run `git`. The scripts do all of it.
- Read earlier runs, by any means: `experiments/`, other branches, git history or the `.git` folder. Each run stands on its own, and `results.tsv` and the current `train.cr` are all you know of the run so far.
- Run `make spec`. The specs check the baseline `train.cr` against the PyTorch original; your branch is meant to diverge from it.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code compiles, runs without crashing and finishes within the time budget.

**Speed counts.** On this library a step takes a few hundred milliseconds, so the budget buys about 700–1,000 optimizer steps. A change that makes each step faster buys more steps, and that can be worth as much as a better model.

**Memory** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically. No single tensor may exceed 2³¹ − 1 elements (8 GiB); the logits, `[DEVICE_BATCH_SIZE × 512, 8192]`, are the largest.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: The very first iteration always establishes the baseline: it runs the training program as is.

## Output format

`bin/train` ends with a summary like this, which `scripts/experiment.sh` reads for you:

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

That is the baseline on a GB10. The program is configured to always stop after 5 minutes, so depending on the computing platform the numbers will differ: val_bpb is only comparable between runs on the same machine. The whole output is in `run.log`, one step per line; read parts of it with `grep` or `tail -n 100 run.log`, never the whole file.

## Results

`scripts/end_iteration.sh` logs every iteration to `results.tsv` (tab-separated, untracked by git). The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — 0.000000 for crashes
3. peak memory in GB, to .1f — 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried — the one you give the script

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	1.375826	4.0	keep	baseline
b2c3d4e	1.371200	4.0	keep	increase MATRIX_LR to 0.05
c3d4e5f	1.380000	4.0	discard	switch to GELU activation
d4e5f6g	0.000000	0.0	crash	double DEVICE_BATCH_SIZE to 512 (logits over 8 GiB)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/dec1-gb10`). Each iteration — one idea, tried and judged — runs in its own **sub-agent**, so that the code and the reasoning of one iteration never fill the context of the session that keeps the loop going. You, the agent the human set up the run with, are the **loop agent**; the sub-agents are **iteration agents**.

```mermaid
flowchart LR
    L["Loop agent"] -->|"brief: one iteration"| I["Iteration agent:<br/>choose, edit, check, commit,<br/>run, fix, judge"]
    I -->|"one line"| L
    I -->|"scripts"| S[("results.tsv and git:<br/>the record")]
```

### The loop agent

Your context has to last the whole run, so read only "Scripts", "Setup", "Resuming a run" and "The experiment loop" up to "One iteration". The rest of this file is for iteration agents, which read it themselves.

LOOP FOREVER:

1. Start an iteration agent **in isolation**, without your conversation's history, and give it this brief:

   > Read `program.md` in the repository's root and carry out one iteration, as its section "One iteration" says. Reply with only the one line that section asks for.

2. Wait for its reply, one line, and keep nothing else from it.
3. If the last three replies all start with `blocked`, stop and tell the human what they say: something outside `train.cr` is broken (the GPU, the data, the toolchain) and more iterations will not fix it. Otherwise go back to 1.

If your harness cannot start sub-agents, carry out "One iteration" yourself, again and again.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. The loop runs until the human interrupts you, or three iterations in a row are blocked, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes about 8 minutes then you can run approx 7/hour, for a total of about 60 over the duration of the average human sleep. The user then wakes up to experimental results, all completed while they slept!

### One iteration

You are an iteration agent: you try one idea and judge it. `results.tsv` is your memory of every earlier iteration, and `train.cr` as it is now holds what they kept; you have no other.

1. **Begin**: `scripts/begin_iteration.sh`. It repairs anything a cut-short iteration left behind and prints the best result so far.
2. **Read** `results.tsv`, the in-scope files listed under "Setup", and the rest of this file.
3. **Choose an idea.** If `begin_iteration.sh` says this is the baseline, make no edit and skip to step 6. Otherwise pick an idea that `results.tsv` shows has not been tried, or that builds on a near-miss. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes.
4. **Edit `train.cr`** with the idea, then type-check it: `crystal build --no-codegen train.cr` (about 2 seconds; prints nothing if it is fine). Fix compile errors now, before the release build. See "Compile errors".
5. **Commit** `train.cr` alone, with the idea as the message: `scripts/commit_idea.sh "<idea>"`.
6. **Run it**: `scripts/experiment.sh`. It takes 7–9 minutes and prints a few lines: `status: ok` with `val_bpb` and `peak_vram_mb`, or a failure status (`compile_error`, `crash`, `diverged`, `timeout`) with the log lines that explain it.
7. **Fix a failure**, if it is something dumb and easy to fix (e.g. a typo, a wrong shape): edit, type-check, `scripts/commit_idea.sh --amend`, and run again. If the lines shown are not enough, read more of `run.log` with `grep` or `tail -n 100 run.log`. If the idea itself is fundamentally broken, or you can't get things to work after more than a few attempts, give up and go on to step 8: the script records a crash. If you give up on a compile error before committing, first discard the edit: `scripts/discard_edit.sh`.
8. **End**: `scripts/end_iteration.sh "<short description of the idea>"`. It records the last run in `results.tsv`, keeps the commit if val_bpb is lower than the best so far, and otherwise resets it. `begin_iteration.sh` shows the keep rule; when it confirms small gains, `end_iteration.sh` may take one more training run before it answers. Do not add `discard` because a gain looks like noise: the script decides. To apply the simplicity criterion, add `keep` (an improvement of ~0 that simplifies the code) or `discard` (a tiny improvement not worth its complexity) after the description.
9. **Reply** with the line `end_iteration.sh` printed, and nothing else. If something outside `train.cr` stopped you — no GPU, missing data, a broken toolchain, a script that refused — reply `blocked <reason in under ten words>` instead, without running `end_iteration.sh`.

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And the branch advances so that later iterations build on what worked.

**Timeout**: `scripts/experiment.sh` stops a run that exceeds 15 minutes (`status: timeout`). Treat it as a failure.

**Diverged**: `status: diverged` means the loss went to NaN or above 100. Treat it as a crash, unless a smaller learning rate is the obvious fix.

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
