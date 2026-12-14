# sft_xlam_s0: which checkpoint to test

Validation exact match on the first 500 rows of raw/val/, at each checkpoint (from `val.jsonl`). The tests were not opened to choose.

| Step | Epoch | Val exact match | Val loss | Parse ok |
| --- | --- | --- | --- | --- |
| 875 | 1.00 | 0.862 | 0.0187 | 0.998 |
| 1750 | 2.00 | 0.866 | 0.0168 | 0.998 |
| 2625 | 3.00 | 0.880 | 0.0194 | 0.998 |
| 3500 **chosen** | 4.00 | 0.886 | 0.0223 | 0.998 |

Rule (fixed before looking): the last checkpoint, unless an earlier one is ahead by more than 2 standard errors, here 0.028.
No earlier checkpoint is ahead by that much: step 3500 is chosen.
