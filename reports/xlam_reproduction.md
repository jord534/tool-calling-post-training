# Reproducing xLAM-1b-fc-r: DeepSeek-Coder-1.3B fine-tuned on xLAM function calling

<!-- the finding first, with its number: fill once results_tables.md exists -->
**Finding:** TODO, e.g. "Fine-tuning DeepSeek-Coder-1.3B-instruct on the 60k public xLAM examples reproduces xLAM-1b-fc-r
on BFCL simple, multiple and parallel (within ±3 points) but not on declining: BFCL irrelevance X vs Y."

## What was compared

| Model | What it is |
| --- | --- |
| B0 | DeepSeek-Coder-1.3B-instruct, untouched |
| SFT | B0 fine-tuned on xLAM-60k (`configs/train/sft_xlam_s0.yaml`), checkpoint chosen on validation: see `sft_xlam_s0_checkpoint.md` |
| REF | Salesforce/xLAM-1b-fc-r, the result to reproduce |
| SFT + no-tool rows | (if run) the same recipe plus 8,000 "no tool fits" rows |

Recipe: full fine-tuning, 4 epochs, learning rate 5e-6 (Salesforce's values), batch of 64, cosine schedule, no weight
decay (our choices: not stated by Salesforce), 2× A100 SXM with DDP, BF16 autocast. Step time, peak memory and
tokens per second: `sft.md`.

All three models were evaluated with the same prompt, greedy decoding, at most 256 new tokens, and the same token budget.

## Results

All tables, with 95% intervals: [`results_tables.md`](results_tables.md), generated from `eval/`.

TODO: copy the main rows here (BFCL simple / multiple / parallel / irrelevance, When2Call over-calling).

## The three expectations, written before any run

1. **Did training add the skill?** TODO: answer and the SFT − B0 differences from `results_tables.md`.
2. **Did we reproduce REF (within 3 points)?** TODO: answer, per category, with the interval.
3. **What does the missing "no tool fits" data cost?** TODO: SFT − REF on irrelevance and When2Call; and what the
   8,000 extra rows changed, if run.

### No-tool data: expectation (written before the run)
SFT + 8,000 "no tool fits" rows (`sft_xlam_no_tool_s0`), compared with SFT, paired 95% intervals:
1. Declining improves: BFCL irrelevance rises (difference above 0, interval excluding 0), and When2Call over-calling falls (difference below 0, interval excluding 0).
2. Calling is kept: on xLAM held-out exact match (2,000 items), the lower bound of the difference stays above −3 points. BFCL calling categories are reported but not decided: with 200–400 items their intervals are wider than ±3.

## Where SFT fails

30 random BFCL errors tagged by hand: [`<model>_bfcl_errors.md`](.). TODO: the biggest group, and what it suggests to fix next.

## Limits

- One seed. A run costs about 2 h 40 min on 2× A100; seeds 1 and 2 would give an interval over training randomness.
- Salesforce's run is only partly known: batch size, schedule, full fine-tuning or LoRA, and their ~8,000 "no tool
  fits" examples (not public). Our construction of such rows is probably simpler than theirs.
- BFCL has changed since the scores on the xLAM model card: we compare on our own pinned version (commit in
  `configs/eval/benchmarks.yaml`), with our scorer following BFCL's matching rules (`docs/scoring.md`).
- REF is left out of the xLAM held-out test: it was very likely trained on those rows.
- A code model: general chat quality is not measured.

## How to rebuild the tables

```bash
uv run python scripts/report_baseline.py                         # b0 and ref (the baseline evaluation)
uv run python scripts/choose_checkpoint.py artifacts/runs/sft_xlam_s0
uv run python scripts/compare.py --sft sft_xlam_s0_epoch4        # add --sft-no-tool <name> if run
uv run python scripts/error_sample.py count sft_xlam_s0_epoch4
```

Each number traces to `eval/<model>/items.jsonl` (one line per test item) and `eval/<model>/metrics.json`
(model, revision, decoding settings).
