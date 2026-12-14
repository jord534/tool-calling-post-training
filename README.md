# Tool calling: fine-tuning DeepSeek-Coder-1.3B on xLAM-60k

Salesforce trained xLAM-1b-fc-r, a small model that calls tools, from DeepSeek-Coder-1.3B-instruct. They also
published 60,000 function calling examples, so the idea here is to fine-tune the same base model on them and see how close we get. On
calling we end up close to their model: +0.5, +3.0 and +1.0 points on BFCL simple, multiple and parallel. On declining we don't:
when no tool fits the question, our model is right 1.2% of the time against 69.2% for theirs, because it almost always calls
something.

## Results

![Share of right answers for B0, SFT and REF. When a tool is needed, SFT is close to REF, from 74.5% to 90.2% on BFCL. When no call is right, SFT is at 1.2% on BFCL irrelevance and 1.1% on When2Call, against 69.2% and 43.0% for REF.](reports/results.png)

B0 is the base model, SFT is ours, REF is Salesforce's xLAM-1b-fc-r. On the left the right answer is a tool call, on the right it
is to call nothing. For When2Call we show 100 minus the over-calling score, so that higher is better everywhere. REF is left out
of xLAM held-out since it was very likely trained on these rows.

<details>
<summary>The same results as a table, with 95% bootstrap intervals</summary>

| Score | B0 | SFT | REF |
| --- | --- | --- | --- |
| xLAM held-out, exact match | 31.4 [29.4, 33.5] | 85.0 [83.2, 86.5] | left out |
| BFCL simple_python | 55.2 [50.5, 60.5] | 90.2 [87.2, 93.2] | 89.8 [86.8, 92.5] |
| BFCL multiple | 45.0 [38.0, 52.5] | 90.0 [85.5, 94.0] | 87.0 [82.5, 91.5] |
| BFCL parallel | 27.0 [21.0, 33.0] | 77.0 [71.0, 82.5] | 76.0 [70.0, 81.5] |
| BFCL parallel_multiple | 15.0 [10.5, 20.5] | 74.5 [68.0, 80.5] | 76.5 [71.0, 82.0] |
| BFCL irrelevance (right = no call) | 46.2 [40.0, 52.9] | 1.2 [0.0, 2.9] | 69.2 [63.3, 75.4] |
| When2Call over-calling (lower is better) | 62.4 [60.3, 64.3] | 98.9 [98.4, 99.3] | 57.0 [54.9, 59.1] |

</details>

- [reports/xlam_reproduction.md](reports/xlam_reproduction.md): the comparison and what we make of it
- [reports/results_tables.md](reports/results_tables.md): all the tables
- [reports/sft.md](reports/sft.md): the training run, its cost and what went wrong
- [reports/baseline.md](reports/baseline.md): B0 and REF before any training

## What we found

1. SFT calls tools about as well as REF, as far as our tests can tell. We had asked for the whole interval to be within
   ±3 points, and with 200 to 400 items per category the intervals are too wide to decide.
2. Declining collapses. xLAM-60k has no example where the right answer is to call nothing, which is the likely cause. B0's 46.2%
   looks better than it is, since most of it is calls that don't parse. REF does decline, with an empty list.
3. We wrote what we expected, and the rules to decide, before the runs. Training added the skill (yes), SFT is within 3 points of
   REF (not decided), and the missing "no tool fits" data costs something (yes, far more than we expected).

## Method

- Data: 56,000 rows to train, 2,000 for validation and 2,000 held out. We drop the 46 training rows longer than 2,048 tokens.
- Training: all the weights, 4 epochs at a learning rate of 5e-6 (Salesforce's values), batch of 64, on 2× A100 with DDP. The
  full recipe is in [sft.md](reports/sft.md).
- Checkpoint: the last one, unless an earlier one is ahead by more than 2 standard errors on validation exact match. The tests
  stay closed until then.
- Export check: the exported weights must be the checkpoint's cast to BF16, bit for bit, with the same tokenizer and the same
  next tokens. We replaced the first tolerance after a checkpoint failed it, [sft.md](reports/sft.md) says why.
- Evaluation: same prompt for the three models, greedy decoding, at most 256 new tokens and the same token budget.
- Intervals: we resample the test items 1,000 times. For a difference, both models are compared on the same resampled items.
- Cost: about 193 min of training. The two instances of the final run cost about $11.58 at the hourly rate, and all the training
  attempts about $20.64. The exact bill was not recorded, and the hourly rate excludes bandwidth.

How answers are scored, with every possible result: [docs/scoring.md](docs/scoring.md)

## Repository

- `configs/`: data preparation, training runs, models and benchmarks to evaluate
- `scripts/`: everything we run, from preparing the data to the tables
- `src/`: the code they share (prompt, data loading, DDP, training step, generation, scoring)
- `eval/`: every answer of the three models with its scores, one folder per model
- `reports/`: the reports, and the raw logs of each Vast rental in `reports/vast_*`
- `docs/`: how scoring works
- `tests/`: tests of the bootstrap intervals

## How to reproduce

The GPU jobs run on [Vast](https://vast.ai): `scripts/vastai_run.sh` rents the instance, runs the job, copies the results back and
destroys it. It needs the `vastai` CLI logged in, an ssh key, and the configs pushed, since the instance clones the repository
(change `REPO_URL` in the script if you use a fork). `HF_WRITE_TOKEN` must have write access to a private Hugging Face repo, which
keeps the checkpoints. We read both tokens with `read -rs`, never on the command line (run this line alone, then paste
one token after the other):

```bash
read -rs HF_TOKEN; read -rs HF_WRITE_TOKEN; export HF_TOKEN HF_WRITE_TOKEN
```

```bash
uv sync

# 1. data
uv run python scripts/prepare_xlam.py configs/data/xlam.yaml

# 2. baseline evaluation (the script stops if eval/b0 or eval/ref exists: move them away first)
JOB=eval MODELS="b0 ref" scripts/vastai_run.sh
uv run python scripts/report_baseline.py

# 3. training
JOB=train HUB_REPO=<user>/<private repo> CONFIG=configs/train/sft_xlam_s0.yaml FAILSAFE_MIN=240 scripts/vastai_run.sh

# 4. checkpoint choice, on validation only
uv run python scripts/choose_checkpoint.py artifacts/runs/sft_xlam_s0

# 5. export + evaluation, with the token budget the baselines used
JOB=eval EXPORTS=sft_xlam_s0@3500 EXPORT_REPO=<user>/<private repo> MODELS=sft_xlam_s0_epoch4 TOKEN_BUDGET=236544 scripts/vastai_run.sh

# 6. tables and figure, then the error sample: move the existing csv away, sample, fill its "tag" column, then count
uv run python scripts/compare.py --sft sft_xlam_s0_epoch4
uv run --with matplotlib python scripts/plot_results.py --sft sft_xlam_s0_epoch4
uv run python scripts/fetch.py configs/eval/benchmarks.yaml
uv run python scripts/error_sample.py sample sft_xlam_s0_epoch4
uv run python scripts/error_sample.py count sft_xlam_s0_epoch4
```

## Limits

- One seed: the intervals cover the choice of test items, not the randomness of training.
- 200 items per category is too few to decide a ±3 point difference, and a broken call counts as a refusal on irrelevance.
- The run that should fix declining, with 8,000 "no tool fits" rows, is ready but was not run. More in
  [xlam_reproduction.md](reports/xlam_reproduction.md#limits).
