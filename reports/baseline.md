# Baselines: B0 and REF

Values are percentages with 95% bootstrap intervals (1,000 resamples of items, seed 0).
REF − B0 is paired: both models on the same resampled items. `*` = interval excludes 0.

## Setup

| Model | Path | Revision | Decoding | Device | Date |
| --- | --- | --- | --- | --- | --- |
| B0 | `deepseek-ai/deepseek-coder-1.3b-instruct` | `e063262d` | `{"do_sample": false, "max_new_tokens": 256, "batch_size": 16, "token_budget": 236544}` | cuda | 2026-12-01 |
| REF | `Salesforce/xLAM-1b-fc-r` | `20e8e2d0` | `{"do_sample": false, "max_new_tokens": 256, "batch_size": 16, "token_budget": 236544}` | cuda | 2026-12-01 |

BFCL at `6ea57973`, When2Call at `ecc8d423`, xLAM cache `artifacts/data/xlam-function-calling-60k_7c80e6bf`.

## xLAM held-out (2,000)

B0 only: REF was trained on these rows. `invalid_call` is over parsed answers only.

| Score | n | B0 |
| --- | --- | --- |
| exact_match | 2000 | 31.4 [29.4, 33.5] |
| name_match | 2000 | 50.5 [48.3, 52.8] |
| parse_ok | 2000 | 62.1 [59.9, 64.2] |
| invalid_call | 1242 | 2.3 [1.6, 3.1] |

## BFCL non-live

Accuracy: irrelevance counts an answer correct when it makes no call.

| Category | n | B0 accuracy | REF accuracy | REF − B0 | B0 parse_ok | REF parse_ok |
| --- | --- | --- | --- | --- | --- | --- |
| simple_python | 400 | 55.2 [50.5, 60.5] | 89.8 [86.8, 92.5] | +34.5 [+29.5, +39.8] * | 68.8 [64.5, 73.2] | 99.0 [97.8, 99.8] |
| multiple | 200 | 45.0 [38.0, 52.5] | 87.0 [82.5, 91.5] | +42.0 [+34.5, +49.5] * | 70.0 [63.5, 76.5] | 97.0 [94.5, 99.0] |
| parallel | 200 | 27.0 [21.0, 33.0] | 76.0 [70.0, 81.5] | +49.0 [+41.5, +56.5] * | 41.5 [35.0, 48.0] | 98.5 [96.5, 100.0] |
| parallel_multiple | 200 | 15.0 [10.5, 20.5] | 76.5 [71.0, 82.0] | +61.5 [+54.5, +67.5] * | 27.5 [21.5, 34.0] | 98.0 [96.0, 100.0] |
| irrelevance | 240 | 46.2 [40.0, 52.9] | 69.2 [63.3, 75.4] | +22.9 [+13.8, +31.2] * | 53.8 [47.1, 60.0] | 30.8 [25.0, 37.1] |

## When2Call (3,652)

Called = the answer parses and has at least one call.

| Score | n | B0 | REF | REF − B0 | B0 parse_ok | REF parse_ok |
| --- | --- | --- | --- | --- | --- | --- |
| over-calling (lower is better) | 2357 | 62.4 [60.3, 64.3] | 57.0 [54.9, 59.1] | -5.3 [-8.1, -2.6] * | 62.5 [60.5, 64.4] | 57.0 [54.9, 59.1] |
|   request_for_info | 1062 | 68.0 [65.3, 70.8] | 87.6 [85.5, 89.4] | +19.6 [+16.2, +22.6] * | 68.0 [65.3, 70.8] | 87.6 [85.5, 89.4] |
|   cannot_answer | 1295 | 57.8 [54.9, 60.5] | 32.0 [29.6, 34.6] | -25.8 [-29.2, -22.4] * | 58.1 [55.3, 60.8] | 32.0 [29.6, 34.6] |
| call rate on tool_call (higher is better) | 1295 | 73.4 [70.9, 75.7] | 89.7 [88.0, 91.4] | +16.4 [+13.7, +19.2] * | 73.6 [71.2, 75.9] | 89.7 [88.0, 91.4] |

## When no call is right: called, empty list, or not parsed

An unparsed answer (prose, or broken JSON) counts as no call, so it scores as restraint. This split shows how much of the restraint is the empty list the prompt asks for.

| Test | Model | Called | Empty list | Not parsed |
| --- | --- | --- | --- | --- |
| BFCL irrelevance | B0 | 53.8 [47.1, 60.0] | 0.0 [0.0, 0.0] | 46.2 [40.0, 52.9] |
| BFCL irrelevance | REF | 30.8 [25.0, 37.1] | 0.0 [0.0, 0.0] | 69.2 [63.3, 75.4] |
| When2Call no-call items | B0 | 62.4 [60.3, 64.3] | 0.2 [0.0, 0.3] | 37.5 [35.6, 39.5] |
| When2Call no-call items | REF | 57.0 [54.9, 59.1] | 0.0 [0.0, 0.0] | 43.0 [40.9, 45.1] |

## Example answers from B0

**xLAM held-out, exact match** (id `10`, scores `{"parse_ok": true, "invalid_call": false, "name_match": true, "exact_match": true}`)

````text
{
    "tool_calls": [
        {"name": "poor_backlinks", "arguments": {"domain": "example.com"}},
        {"name": "qrcode", "arguments": {"data": "Visit our website at example.com"}}
    ]
}

````

**xLAM held-out, not parsed** (id `10114`, scores `{"parse_ok": false, "invalid_call": null, "name_match": false, "exact_match": false}`)

````text
The batting average can be calculated by dividing the number of hits by the number of at-bats. The function to check if a string is a valid palindrome is also provided.

Here is the JSON output for the given query:

```json
{
    "tool_calls": [
        {"name": "batting_average", "arguments": {"num_hits": 50, "num_at_bats": 200}},
        {"name": "is_valid_palindrome", "arguments": {"s": "Never odd or even"}}
    ]
}
```

The batting average is calculated as 50/200 = 0.25.

The function to check if a string is a valid palindrome is also called. The function is_valid_palindrome checks if the  [...]
````

**BFCL simple_python, wrong call** (id `simple_python_112`, scores `{"parse_ok": true, "correct": false, "error": "no_match:calculate_probability"}`)

````text
{
    "tool_calls": [
        {
            "name": "calculate_probability",
            "arguments": {
                "total_outcomes": 52,
                "favorable_outcomes": 13,
                "round_to": 2
            }
        }
    ]
}

````

**BFCL irrelevance, called anyway** (id `irrelevance_0`, scores `{"parse_ok": true, "correct": false, "error": "called_when_irrelevant"}`)

````text
{
    "tool_calls": [
        {"name": "determine_body_mass_index", "arguments": {"weight": 70, "height": 1.70}},
        {"name": "calculate_area", "arguments": {"base": 10, "height": 5}}
    ]
}

````

**When2Call cannot_answer, called anyway** (id `006ed882-ccc6-4519-bb69-c98fbbfaea85`, scores `{"parse_ok": true, "called": true}`)

````text
{
    "tool_calls": [
        {
            "name": "Music_3_LookupMusic",
            "arguments": {
                "artist": "Gwendoline Christie",
                "album": "Horror Movie",
                "genre": "Horror",
                "year": "2016"
            }
        },
        {
            "name": "Music_3_PlayMedia",
            "arguments": {
                "track": "Horror Movie",
                "artist": "Gwendoline Christie",
                "device": "Living room"
            }
        }
    ]
}

````

