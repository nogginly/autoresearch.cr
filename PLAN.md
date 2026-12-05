# `autoresearch.cr`: plan

Nov 21, 2026

See [SCOPE.md](SCOPE.md) for the goal and [DESIGN.md](DESIGN.md) for how the pieces fit.

## Principles

- **Parity before performance.** Each piece is checked against a fixture from the PyTorch original before it is built on.
- **Library gaps go upstream.** If the port strains tensomite, the fix is an issue and a PR there. This repo works around nothing it can ask for.
- **Always runnable.** Every milestone ends with something that builds, runs and has a measurable exit.
- **Scaled down first.** The reference size comes last, when tensomite's M14 allows it.
- **Evidence in the PR.** A milestone's exit is shown by logs or numbers in its PR, not asserted.

## Where the work is tracked

Tensomite's issues #156 to #176 were written for this port. A-01 to A-06 (tensomite#171 to #176) and the data-tool issues D-02 to D-05 are this repo's work: the A issues were deleted there and the D issues closed as won't-fix. The milestones below replace them, and each milestone's exit criteria carry the acceptance detail. The library issues (G-01 to G-09, D-01) and the epic (#156) stay in tensomite. New library gaps found along the way are opened in tensomite and linked from here.

| Gap | Found in | Tensomite | Here meanwhile |
|---|---|---|---|
| A `Module` silently ignores children held in a `Hash`, so a keyed collection such as `train.py`'s `value_embeds` cannot be expressed | M1 | [#188](https://github.com/nogginly/tensomite.cr/issues/188), fixed in 0.8.1 | none: `value_embeds` is a `Hash` keyed by layer, and every parameter has `train.py`'s name |
| Listing a child module's parameters (`child.params`) renames the shared `Parameter`s relative to that child, until the root lists them again | M2 | to report | `GPT` selects parameters by name prefix from the root (`params_named`) |
| `Unview` sums serially on CUDA and Metal when a small tensor is broadcast over a large one: the per-layer scalars' gradients take 94% of a GB10 training step and 87% on the M5 Pro | before M3 (`make profile`) | [#192](https://github.com/nogginly/tensomite.cr/issues/192): 22 times faster in 0.8.2, at the speed of dense ops in 0.8.3 | none |

| Here | Original key | Tensomite |
|---|---|---|
| M0 Foundation (done, #1) | | |
| M1 Reference fixtures and the model (done, #3) | A-01, A-02 | |
| M2 The optimizer (done, #4) | A-03 | G-02, G-03 (done in 0.8.0) |
| M3 Data tools and the dataloader (done, #6) | D-02 to D-05 | D-01 (done in 0.8.0) |
| M4 Training loop and metric | A-04, A-05 | G-05 (done), memory high-water mark (done in 0.8.4) |
| M5 The agent loop | A-06 | G-09 (done) |
| M6 Reference scale | | G-01, G-07, G-08, fused cross-entropy (M14) |

## Order

```mermaid
flowchart LR
    M0["M0 Foundation"] --> M1["M1 Fixtures and model"]
    M0 --> M3["M3 Data tools and dataloader"]
    M1 --> M2["M2 Optimizer"]
    M1 --> M4["M4 Loop and metric"]
    M2 --> M4
    M3 --> M4
    M4 --> M5["M5 Agent loop"]
    M5 --> M6["M6 Reference scale"]
    T["tensomite M14"] -.-> M6
    style M5 stroke:#2b8a3e,stroke-width:3px
    style M6 stroke:#d9480f,stroke-width:3px
    style T stroke:#d9480f,stroke-width:3px
```

M1 and M2 can run alongside M3: one needs Python and PyTorch, the other needs the network and the dataset. Green is the exit of the project (SCOPE's success criteria); orange depends on work outside this repo.

## Milestones

### M0: Foundation (done)

1. Add the `Makefile` that `ops.yml` calls (`spec`, `lint`, `build`, `test`), a spec helper, and an ameba configuration. `make` is the primary interface; `ops` wraps it as a convenience.
2. Commit the [spike](#bringing-in-the-spike) unchanged in logic, as the first commit after the foundation, under `spikes/`.
3. Fill in `README.md` and `DEVELOPMENT.md` (build, test, device flags, the `--release` build for runs).
4. Commit `shard.lock`, and add CI that runs `make test` and `make build` on Linux and macOS.

Exit: `make test` passes in CI on Linux and macOS, `make build` builds the spike, and the README's quick start works from a clean checkout.

### M1: Reference fixtures and the model (done)

1. A script under `scripts/fixtures/` that runs the original's model on a tiny configuration with pinned PyTorch, on CPU in `F32`, and writes SafeTensors fixtures: weights, one batch, loss, per-parameter gradients, per-token losses. Substitutions (no BF16 casts, `scaled_dot_product_attention` with the same window mask in place of FlashAttention 3) are stated in the script and the fixtures' README.
2. The model in `train.cr`, from the spike, loaded from the fixture weights with `Module#load(transposed:)`.
3. Specs for loss, gradients and per-token loss, plus parameter counts and FLOPs per token against the original at depth 8.

Exit: loss and gradients match within the documented tolerance on CPU/BLAS, on CUDA (the GB10) and on Metal (the M5 Pro); counts equal the original's; fixtures regenerate from one command.

### M2: The optimizer (done)

1. `MuonAdamW` in `train.cr`, from the spike, with the original's per-group settings and its schedules (learning-rate multiplier, momentum warm-up, weight-decay decay).
2. Fixtures: parameters after 1 and 5 steps from fixed gradients, with the schedule values used.
3. `state` and `restore` round-trip, so a run can resume.
4. Decide where Muon lives (Decision E: in `train.cr`).

Exit: updated parameters match the fixtures within tolerance; the optimizer step costs under a few percent of a training step at depth 8 (measured, recorded); Decision E recorded.

Measured (`make bench`, a 2^19-token step scaled from one micro-batch of `MAX_SEQ_LEN` tokens per sequence):

| Device | Micro-batch | Forward and backward | Training step (2^19) | Optimizer step | Share |
|---|---|---|---|---|---|
| BLAS, 4-core Linux container | 1 × 2048 | 4.66 s | 1,193 s | 3.50 s | 0.29% |
| Metal, M5 Pro | 8 × 2048 | 22.6 s | 723 s | 0.192 s | 0.026% |
| CUDA, GB10 | 8 × 2048 | 25.7 s | 823 s | 0.109 s | 0.013% |

### M3: Data tools and the dataloader (done)

1. **Inspect first.** Read real shards and record the Parquet codec, encodings and row-group sizes. That decides how large the reader is.
2. A `prepare` tool in this repo: `fetch`, `train-tokenizer`, `tokenize`, each resumable and each its own source file.
3. A Parquet string-column reader, and a BPE trainer, both inside the tool and neither in tensomite.
4. Token shards (documented format) and the token-bytes table.
5. A dataloader over the token shards with the original's best-fit packing, BOS-aligned rows, train and validation split.

Exit: token ids for the first documents equal what `prepare.py` produces; tokenizer merges equal `rustbpe`'s on a fixed corpus (or each difference is explained); batches equal `make_dataloader`'s; `prepare` re-runs without redoing finished work.

### M4: Training loop and metric

1. The loop in `train.cr`: gradient accumulation, time budget excluding the first ten steps, EMA loss, fast fail, the original's per-step line and summary block.
2. `evaluate_bpb` in the fixed harness, with a parity fixture.
3. A device flag (`--device cpu|blas|cuda|metal`); apps must choose, as tensomite's `finetune` does.
4. Peak memory for the summary: `device.reset_peak` at the start of the run, `device.peak_live_bytes / 2**20` at the end (tensomite 0.8.4), as `train.py` uses `max_memory_allocated`.
5. A scaled-down profile (Decision H) with its own baseline numbers.

Exit: a scaled-down run finishes inside its budget on BLAS, the GB10 and the M5 Pro, and prints a block that `program.md`'s greps parse; `val_bpb` on the fixture batch equals the original's to four significant digits; two runs with one seed give identical losses.

The schedules follow the share of the budget used, as `train.py`'s do, so two runs' losses agree only while their timings do. The first eleven steps are untimed and see the same schedules, so the determinism check compares them exactly.

Baselines, `small` profile, one run each:

| Device | Steps in budget | Final loss | `val_bpb` | `peak_vram_mb` | Evaluation |
|---|---|---|---|---|---|
| BLAS (4-core container) | 49 | 5.73 | 2.0147 | 4,010 | 75 min |
| CUDA, GB10 | 1,017 | 3.84 | 1.3758 | 4,049 | under 107 s |
| Metal, M5 Pro | 693 | 3.95 | 1.4151 | 4,048 | under 172 s |

`val_bpb` depends on the device, since a faster device trains more steps in the budget. The agent compares runs on one device only.

### M5: The agent loop

1. `program.md` for Crystal: the original's loop, plus the build step, how to read compile errors, and a short tensomite API cheat-sheet. Everything that follows a rule is in scripts the agents call: `start_run.sh` and `resume_run.sh` (set up or resume a run), `begin_iteration.sh` (repair what a cut-short iteration left, report the best so far), `experiment.sh` (build and run under a 15-minute watchdog, write the log, print a short result) and `end_iteration.sh` (record the row, keep or reset, print the one-line reply). The agents do only what needs judgement. The scripts need no shell redirection, which some harnesses reject. Each iteration runs in an isolated sub-agent that replies with that one line, so the loop agent's context stays small enough for local models.
2. A smoke test: an agent runs the loop on the scaled-down profile unattended, ten cycles at least, including one recovered compile error and one crash.

Exit: the cycles' `results.tsv`, the commit log and a short write-up (what worked, what confused the agent, what the cheat-sheet lacked) are committed. This is the project's success criterion.

The evidence goes under `experiments/<tag>/`: `results.tsv` copied from the run, `git log --oneline` of the run's branch as `commits.txt`, and `NOTES.md` for the write-up. The run's branch itself is pushed as it stands, kept commits and all.

### M6: Reference scale

Depends on tensomite's M14. On the GB10, run depth 8 and sequence 2,048, record tokens per second, memory and `val_bpb` against the original's, with every deviation stated. If M14 is not done, record what the scaled-down profile reaches and what blocks the rest.

Exit: a table of reference-scale results, or a written account of what blocks them.

## Bringing in the spike

The spike (`spike_gpt.cr`) is a 4-layer, 0.9 M-parameter model with the original's structure and a MuonAdamW built on tensomite 0.8's `updates` hook. On a toy task its loss fell from 5.545 to 0.0014 in 200 steps (its default), and accumulation matched a single batch at every printed step. It proves the pieces run; it does not prove they match.

1. **Commit it as it is** to `spikes/gpt_spike.cr`, changing only `require "./src/tensomite"` to `require "tensomite"` (and the BLAS require likewise). That commit is the provenance; later commits change it.
2. **Absorb it in pieces**, each at its milestone and checked by the fixtures: the model in M1, the optimizer in M2, the training-loop fragment (the accumulation path) in M4.
3. **Delete `spikes/`** when the last piece is absorbed. The history keeps it.

The spike's synthetic data, device constant, hard-coded sizes and hyperparameters do not carry over. The model, optimizer and accumulation code do, with these changes:

- Sizes come from a depth (`model_dim` rounded to a multiple of the head dimension), as in the original.
- `-sin` is passed to `rope`, as the spike does, with a comment saying why.
- Muon works on `[out, in]` copies of tensomite's `[in, out]` weights; the original's tall-or-wide choice, NorMuon axis and learning-rate scale depend on it.
- The RMSNorm epsilon is the original's (`Float32::EPSILON`), a named constant.
- The sliding window is inclusive, as FlashAttention's is: query `i` sees key `j` when `0 <= i - j <= window`. The spike's mask used `i - j < window`, one key short on every `S` layer; the M1 fixture fails on it.

## The original, pinned

The port follows [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) at commit `228791fb499afffb54b46200aca536f79142f117` (25 March 2026; `train.py` last changed in `ebf3578`). The fixture scripts fetch that commit and check the SHA-256 of `train.py` and `prepare.py`. Moving to a later commit is a deliberate change: update the pin, regenerate the fixtures, and port whatever changed.

## Decisions

Lettered as in tensomite; each is recorded here when made.

- **A. This repo is the application; tensomite stays the library.** Settled. Gaps go upstream.
- **B. One editable file, one fixed harness.** `train.cr` mirrors `train.py`; `src/autoresearch/` mirrors `prepare.py`. Settled.
- **C. Specs load `train.cr` through a compile flag.** Settled at M1. The file ends with `main` guarded by `{% unless flag?(:autoresearch_spec) %}`, so specs can require its model and optimizer without running it; `make spec` passes the flag and `spec_helper.cr` refuses to compile without it, so a bare `crystal spec` cannot start a run. Splitting model and optimizer into files the agent also edits would break the one-file contract; a run-time guard (an environment variable) would start training when forgotten.
- **D. Data preparation is a tool, and training reads token shards.** Settled (tensomite's Decision 1). Parquet and the BPE trainer stay out of the training binary and its compile time.
- **E. Where Muon lives.** Settled at M2: all of `MuonAdamW`, Newton–Schulz and its coefficients included, is in `train.cr`, as it is in `train.py`, so the agent can edit every part of it and the port needs nothing upstream. **Pending:** once M2 is done, revisit offering a generic `Muon` in tensomite for other projects; the port would not have to depend on it.
- **F. Python only for fixtures.** Settled. Fixtures are committed, so CI needs no Python.
- **G. `F32` until tensomite has BF16 compute.** Settled. Fixtures are made in `F32` with the original's BF16 casts removed.
- **H. Profiles.** Settled before M4. The project's aim is that the loop runs unattended on the GB10 and finds real gains there; tensomite's testing comes with it, and improving `program.md` comes later. That calls for many fast experiments, so the profile is sized by optimizer steps per budget, not tokens.

  | | `small` (the default) | `reference` (M6) |
  |---|---|---|
  | Depth, width, heads | 4, 256, 2 | 8, 512, 4 |
  | `MAX_SEQ_LEN` | 512 | 2,048 |
  | `TOTAL_BATCH_SIZE`, `DEVICE_BATCH_SIZE` | 2^14, 32 (no accumulation) | 2^19, 64 or fewer (8 GiB tensors) |
  | Data, vocabulary, recipe, `TIME_BUDGET`, `EVAL_TOKENS` | the original's | the original's |
  | Steps in 300 s on the GB10 (tensomite 0.8.3) | about 1,000, measured at 293 ms per 32 × 512 step | about 7, at 44.5 s per step |

  The original takes 953 steps in its budget, so `small` keeps the schedules (momentum warm-up over 300 steps, warm-down over the second half) working as designed, and matches Karpathy's own advice for smaller machines (depth 4, shorter context, about 2^14 tokens per step). The harness picks `MAX_SEQ_LEN` with a compile flag, `-Dreference` for 2,048; the data and cache are shared. `train.cr` holds `small`'s hyperparameters as plain constants the agent edits. `EVAL_TOKENS` stays the original's unless M4 measures evaluation as too slow or the seed-to-seed spread of `val_bpb` calls for a keep threshold in `program.md` (M5). Every reported `val_bpb` states the profile.
- **I. Reference machines.** Settled. The GB10 (DGX Spark, CUDA) carries long runs and the reference numbers from M4 on. The M5 Pro (Metal) is a supported device, not a fallback: every exit that runs a model on a GPU is shown on both, and the scaled-down profile has a baseline on each. Hosted CI has no GPU, so GPU evidence comes from runs on these two machines, pasted into the PR.
- **J. ZSTD through libzstd.** Settled at M3. The shards are ZSTD-compressed; `bin/prepare` decompresses with the system's libzstd through a ~30-line binding, used by no other program. A pure-Crystal decoder (over 1,000 lines) and a Python conversion (against Decision F) were the alternatives.
- **K. When to keep an experiment.** Settled after M5's first GB10 run. The default is the original's rule: keep any change whose `val_bpb` is lower. Runs on one device are not bit-identical, since the schedules follow wall-clock time (M4), so a small gain may be noise: the baseline's standard deviation was 0.00025 and the best configuration's 0.00004, and 16 of the 28 keeps gained less than 0.0005 (`experiments/dec1-gb10/NOTES.md`). The opt-in `KEEP_CONFIRM_BELOW` (suggested 0.0005) makes `end_iteration.sh` rerun a gain below it once, keep it only if the rerun also beats the best, and record the mean of the two runs; a rerun costs one extra training run. `begin_iteration.sh` shows which rule is active.
- **L. Isolated runs.** Settled after M5's second GB10 run. That run's agent read `experiments/dec1-gb10` and adopted its best configuration in one step, so the runs were not independent. Now `AUTORESEARCH_RUN_DIR` gives a run its own git worktree, without `experiments/`; the agent runs no `git` (`commit_idea.sh` and `discard_edit.sh` do it); and `program.md` forbids reaching earlier runs by any means. Residual: the worktree shares the main repository's `.git`, which the harness's sandbox must leave readable for the scripts, so a determined agent could still read history from it.

## Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Parquet shards use a codec that needs a native decompressor | A larger M3, or an FFI dependency in the tool | Inspect first (M3 step 1); keep it in the tool; consider converting once with Python as a stopgap, clearly marked |
| PyTorch's CPU path differs numerically from the original's GPU path | Fixture tolerances too loose to catch a bug | Tolerances set per check from measured PyTorch CPU-versus-GPU differences; compare gradients, not only losses |
| Tensomite's speed makes the five-minute budget buy few tokens | Experiments too noisy to rank | Scaled-down profile; record tokens per step; longer budget as a profile setting |
| Crystal rebuilds add to every experiment | Fewer cycles overnight | Tensomite's measurement says acceptable; keep `train.cr` free of heavy macros; `--release` for runs |
| Agent unfamiliar with tensomite's API | Wasted cycles on compile errors | Cheat-sheet in `program.md`; the M5 write-up feeds it |
| Upstream M14 slips | M6 blocked | M6 is a stretch; M0 to M5 deliver the project |
| Tensomite is young and one-maintainer | API churn | Pin `~> 0.8.4`; upgrade deliberately |