# sft_xlam_s0_epoch4: 30 BFCL errors, tags checked by hand

A random sample (seed 0) of the errors in `eval/sft_xlam_s0_epoch4/items.jsonl`; tags in `sft_xlam_s0_epoch4_bfcl_errors.csv`.

| Reason | Count | Share |
| --- | --- | --- |
| called when it shouldn't | 17 | 57% |
| wrong value | 6 | 20% |
| wrong tool | 4 | 13% |
| missing argument | 3 | 10% |

By category:

| Category | Reason | Count |
| --- | --- | --- |
| irrelevance | called when it shouldn't | 17 |
| multiple | missing argument | 1 |
| multiple | wrong tool | 1 |
| parallel | wrong tool | 2 |
| parallel | wrong value | 2 |
| parallel_multiple | wrong tool | 1 |
| parallel_multiple | wrong value | 2 |
| simple_python | missing argument | 2 |
| simple_python | wrong value | 2 |
