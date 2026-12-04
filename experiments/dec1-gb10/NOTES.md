# Run `dec1-gb10`

The first full agent loop, on the GB10 (CUDA), with the `small` profile and a 5-minute training budget. The loop ran on and off over several sessions in the user's own agent harness, using `program.md` and the scripts in `scripts/`.

- `results.tsv`: every experiment, as the loop recorded it.
- `commits.txt`: `git log --oneline` of the branch `autoresearch/dec1-gb10`, newest first. These are the kept commits, on top of baseline `0ca1042`.

## Outcome

| | Value |
|---|---|
| Experiments | 97 (29 keep, 68 discard, 0 crash) |
| Baseline `val_bpb` | 1.377971 |
| Best `val_bpb` | 1.358511 (`c8d150e`), 1.4% lower |
| Files changed | `train.cr` only (39 insertions, 26 deletions) |

```mermaid
flowchart LR
  A["Baseline<br/>1.3780"] --> B["Optimiser settings<br/>1.3693"]
  B --> C["Adam betas<br/>1.3678"]
  C --> D["Grouped-query attention<br/>1.3656"]
  D --> E["Shorter windows,<br/>momentum ramp, LR tail<br/>1.3622"]
  E --> F["Per-layer window ladder<br/>1.3585"]
```

## What the agent found

1. **Optimiser settings**: warmdown 0.6, final LR fraction 0.05, weight decay 0.1, matrix LR 0.03, softcap 12, Muon momentum 0.80 to 0.90 over 50 steps, Adam betas (0.3, 0.99).
2. **Grouped-query attention**: two query heads share one key/value head. The agent ported it into `train.cr` itself.
3. **Cheaper early attention**: the sliding windows of the first two layers shrank from half the context to 2 and 32 tokens. Each cut bought more steps in the fixed budget. The first layer now sees about 2 tokens; the last layer still needs the full context.

## Noise

Identical code scored 1.375826 in M4 and 1.377971 here, a spread of about 0.002. Most single keeps gained less than that, so many of them are probably noise; the total gain of 0.019 is about ten times the spread. Decision K in `PLAN.md` covers this.

The agent once discarded a lower score on its own judgement: `f2423dc` scored 1.363849 against a best of 1.363860 and was recorded as discard, "within noise". The script's rule would have kept it.

## Not seen in this run

- No crash: every experiment finished.
- No compile error is visible: they are caught before commit, and the harness transcript was not kept.
