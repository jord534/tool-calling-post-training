# Reproducing xLAM-1b-fc-r: DeepSeek-Coder-1.3B fine-tuned on xLAM function calling

After fine-tuning on the public xLAM-60k, DeepSeek-Coder-1.3B calls tools about as well as xLAM-1b-fc-r, but it almost
never declines. SFT − REF is +0.5, +3.0 and +1.0 points on BFCL simple, multiple and parallel. On BFCL irrelevance, where
no tool fits the question, SFT is right 1.2% of the time, against 69.2% for REF and 46.2% for B0. On When2Call it calls a
tool on 98.9% of the items where it shouldn't, against 57.0% for REF.

So on both scores, declining got worse than before training. We need to be careful with B0's 46.2% though, since most of it
is calls that don't parse rather than real refusals (see [How each model declines](#how-each-model-declines)).

## What was compared

| Model | What it is |
| --- | --- |
| B0 | DeepSeek-Coder-1.3B-instruct, untouched |
| SFT | B0 fine-tuned on xLAM-60k (`configs/train/sft_xlam_s0.yaml`), checkpoint chosen on validation: see `sft_xlam_s0_checkpoint.md` |
| REF | Salesforce/xLAM-1b-fc-r, the result to reproduce |
| SFT + no-tool rows | not run: the same recipe plus 8,000 "no tool fits" rows |

Recipe: full fine-tuning, 4 epochs, learning rate 5e-6 (Salesforce's values), batch of 64, cosine schedule, no weight
decay (our choices: not stated by Salesforce), 2× A100 SXM with DDP, BF16 autocast. Step time, peak memory and
tokens per second: `sft.md`.

B0, SFT and REF were evaluated with the same prompt, greedy decoding, at most 256 new tokens, and the same token budget.

## Training

![Training loss, validation loss, validation exact match and learning rate](sft_xlam_s0_curves.png)

Validation exact match goes from 0.314 before training to 0.886 at step 3500. Most of the gain is in the first epoch (0.862
at step 875), and from step 1925 on it stays between 0.878 and 0.888. Validation loss is lowest at the end of epoch 2
(0.0168) and then rises to 0.0223, so the last two epochs bring little on exact match while the loss gets worse. We still
took the last checkpoint since that was the rule: keep the last one unless an earlier one is ahead by more than 2 standard
errors (0.028 here), and none was. Details in [`sft.md`](sft.md) and [`sft_xlam_s0_checkpoint.md`](sft_xlam_s0_checkpoint.md).

## Results

| Score | B0 | SFT | REF |
| --- | --- | --- | --- |
| xLAM held-out, exact match | 31.4 [29.4, 33.5] | 85.0 [83.2, 86.5] | left out |
| BFCL simple_python | 55.2 [50.5, 60.5] | 90.2 [87.2, 93.2] | 89.8 [86.8, 92.5] |
| BFCL multiple | 45.0 [38.0, 52.5] | 90.0 [85.5, 94.0] | 87.0 [82.5, 91.5] |
| BFCL parallel | 27.0 [21.0, 33.0] | 77.0 [71.0, 82.5] | 76.0 [70.0, 81.5] |
| BFCL parallel_multiple | 15.0 [10.5, 20.5] | 74.5 [68.0, 80.5] | 76.5 [71.0, 82.0] |
| BFCL irrelevance | 46.2 [40.0, 52.9] | 1.2 [0.0, 2.9] | 69.2 [63.3, 75.4] |
| When2Call over-calling (lower is better) | 62.4 [60.3, 64.3] | 98.9 [98.4, 99.3] | 57.0 [54.9, 59.1] |
| When2Call call rate on tool_call (higher is better) | 73.4 [70.9, 75.7] | 98.3 [97.6, 99.0] | 89.7 [88.0, 91.4] |

Percentages with 95% bootstrap intervals. All the tables are in [`results_tables.md`](results_tables.md), generated from
`eval/`.

On xLAM held-out, SFT gets 85.0 [83.2, 86.5] on 2,000 rows, against 88.6 on the 500 validation rows. The validation score has
an interval of about ±3 points, so the two overlap, even if held-out is a bit lower. REF is left out because it was very
likely trained on these rows.

## The three expectations, written before any run

The differences are paired, meaning both models are compared on the same resampled items. They are in points.

### 1. Did training add the skill?

Yes. SFT − B0 is above 0 with its whole interval everywhere we said it should be:

| Score | SFT − B0 |
| --- | --- |
| xLAM held-out, exact match | +53.5 [+51.1, +55.9] |
| BFCL simple_python | +35.0 [+30.0, +40.2] |
| BFCL multiple | +45.0 [+37.5, +53.0] |
| BFCL parallel | +50.0 [+43.0, +57.5] |
| BFCL parallel_multiple | +59.5 [+52.0, +66.5] |

### 2. Did we reproduce REF (within 3 points)?

Not decided. The rule, fixed before the runs, asks for the whole 95% interval to be inside ±3 points, and none of the three is:

| Category | Items | SFT − REF |
| --- | --- | --- |
| simple_python | 400 | +0.5 [-2.5, +3.5] |
| multiple | 200 | +3.0 [-1.5, +8.0] |
| parallel | 200 | +1.0 [-4.0, +6.5] |

This is a limit of our design. The width of these intervals comes from the number of test items, so even a true difference of
0 would give about ±3 points on simple and ±5 on the other two. For multiple and parallel the rule was out of reach in
practice, even for a model as good as REF.

*Reading made after seeing the results.* On these three categories every estimate is at or above REF, and the lower bounds say
SFT is at most 2.5, 1.5 and 4.0 points below it. So we don't see SFT falling behind on calling, but we can't claim the two
models are within 3 points either.

### 3. What does the missing "no tool fits" data cost?

SFT is worse than REF at declining, as expected, but by far more than we expected:

| Score | B0 | SFT | REF | SFT − REF |
| --- | --- | --- | --- | --- |
| BFCL irrelevance | 46.2 | 1.2 | 69.2 | -67.9 [-73.8, -61.7] |
| When2Call over-calling | 62.4 | 98.9 | 57.0 | +41.8 [+39.8, +43.8] |

SFT is also behind B0 on both, so training did not just fail to teach declining, it removed most of what looked like it.

*Likely cause (interpretation).* None of the 60,000 rows of xLAM-60k has an empty answer: a tool is called in every one of
them. The model only ever sees questions followed by a call, so that's what it learns to do. Its higher call rate on the
When2Call items that do need a tool (98.3 against 89.7 for REF) is probably the same habit, and not a better sense of when to
call. We haven't tested this, that's what the next experiment is for.

## How each model declines

The irrelevance score counts any answer that isn't a valid call as correct. So let's look at what the models actually wrote
on the 240 irrelevance items when the answer didn't parse:

| Model | Scored correct | What these answers are |
| --- | --- | --- |
| B0 | 111 | 86 contain a call that doesn't parse, 25 don't |
| SFT | 3 | 3 contain a call that doesn't parse |
| REF | 166 | 163 are a bare `[]`, 3 are a sentence saying the tools don't fit |

- REF really declines, with an empty list. It writes `[]` and not `{"tool_calls": []}`, so our parser can't read it and
  `results_tables.md` shows it under "Not parsed" and not under "Empty list". The score is right either way.
- B0 rarely declines. Without the broken calls, only 25 of 240 answers (10.4%) are left.
- SFT never declines here: its 1.2% is 3 broken calls.

So the drop from 46.2% to 1.2% is real as a score, but a good part of it is SFT writing valid JSON where B0 didn't. What
doesn't depend on this is the gap between SFT and REF.

## Where SFT fails

We took 30 of SFT's BFCL errors at random and gave each one a tag:

| Reason | Count | Share |
| --- | --- | --- |
| called when it shouldn't | 17 | 57% |
| wrong value | 6 | 20% |
| wrong tool | 4 | 13% |
| missing argument | 3 | 10% |
| broken JSON | 0 | 0% |

An answer can be wrong in several ways, so we keep the first tag that fits, in this order: broken JSON, called when it
shouldn't, wrong tool (wrong name or wrong number of calls), missing argument, wrong value. The tags were proposed by this rule
and then checked by hand.

The biggest group is again calling when no tool fits: these are all the irrelevance items of the sample. Among the 13 others:

- 3 of the 4 "wrong tool" errors use the right tool but make too few calls, like one call for two films instead of two.
- The wrong values don't share one cause: 50 mH written as 0.5 instead of 0.05, a hotel stay one night too short, or
  `"5 * 2800.0"` given as text instead of the number.

So the first thing to fix is declining. 30 errors is a small sample, the shares only give an order of magnitude. Counts per
category are in [`sft_xlam_s0_epoch4_bfcl_errors.md`](sft_xlam_s0_epoch4_bfcl_errors.md), and the 30 rows in
[`sft_xlam_s0_epoch4_bfcl_errors.csv`](sft_xlam_s0_epoch4_bfcl_errors.csv).

## Next experiment (not run)

The idea is to give SFT the examples it is missing: 8,000 training rows where we pair a question with the tools of another row,
and the answer is `[]`. The config is ready (`configs/train/sft_xlam_no_tool_s0.yaml`). It has 4,000 steps instead of 3,500, so
at the pace of the main run (about 3 h 15 min on 2× A100) it should take about 3 h 40 min. We stopped here, so what follows is
only what we expect from this run, as we wrote it before seeing any of its results:

SFT + 8,000 "no tool fits" rows (`sft_xlam_no_tool_s0`), compared with SFT, paired 95% intervals:
1. Declining improves: BFCL irrelevance rises (difference above 0, interval excluding 0), and When2Call over-calling falls (difference below 0, interval excluding 0).
2. Calling is kept: on xLAM held-out exact match (2,000 items), the lower bound of the difference stays above −3 points. BFCL calling categories are reported but not decided: with 200–400 items their intervals are wider than ±3.

## Limits

- One seed. A run takes about 3 h 15 min on 2× A100, validation included; seeds 1 and 2 would give an interval over training
  randomness. Our intervals only cover the choice of test items, not this randomness.
- Expectation 2 could not be decided on multiple and parallel: with 200 items the interval is wider than the ±3 points we asked
  for.
- The irrelevance score credits any answer that is not a valid call, so a broken call counts as a refusal. This helps B0 most.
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
(model, revision, decoding settings). The counts of [How each model declines](#how-each-model-declines) come from:

```python
import json, re
for m in ["b0", "sft_xlam_s0_epoch4", "ref"]:
    rows = [json.loads(l) for l in open(f"eval/{m}/items.jsonl")]
    out = [r["output"].strip() for r in rows if r["category"] == "irrelevance" and r["scores"]["correct"]]
    broken = sum(bool(re.search(r'"tool_calls"\s*:\s*\[\s*\{', o)) for o in out)   # a call inside tool_calls
    print(m, len(out), "broken calls:", broken, "bare []:", out.count("[]"))
```
