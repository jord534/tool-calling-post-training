# How answers are scored

Every generated answer goes through `parse_answer`, then through the scorer of its test set.
Each item's result is stored in `eval/<model>/items.jsonl` under `scores`; `get_ci` turns those into averages with 95% intervals.

Code: `src/tool_calling_post_training/evaluate.py` (`parse_answer`, `score_calls`, `score_bfcl`, `get_ci`) and `scripts/eval_model.py` (`score_item`).

## Flow

```mermaid
flowchart TD
    OUT["generated text"] --> TEST{"which test set?"}

    TEST -->|"xlam_test / xlam_val"| X1
    TEST -->|"bfcl"| B0
    TEST -->|"when2call"| W1

    subgraph XLAM["xLAM held-out: score_calls"]
        X1{"parse_answer:<br/>valid tool_calls JSON?"}
        XN["parse_ok False<br/>invalid_call None<br/>name_match False<br/>exact_match False"]
        X2["three separate checks:<br/>invalid_call = a tool not offered,<br/>or an argument not in its schema<br/>name_match = same tool names, same counts<br/>exact_match = same calls, any order"]
        XY["parse_ok True<br/>+ the three results"]
        X1 -->|no| XN
        X1 -->|yes| X2 --> XY
    end

    subgraph BFCL["BFCL: score_bfcl"]
        B0{"category =<br/>irrelevance?"}
        B1{"no call?<br/>empty list, or not parsed"}
        BI_OK["correct True<br/>error None"]
        BI_BAD["correct False<br/>error called_when_irrelevant"]
        B2{"parses?"}
        B2_BAD["correct False<br/>error parse_failed"]
        B3{"same number<br/>of calls?"}
        B3_BAD["correct False<br/>error wrong_count"]
        B4{"each expected call matches<br/>a different model call?<br/>name, arguments, accepted values"}
        B4_BAD["correct False<br/>error no_match:function"]
        B_OK["correct True<br/>error None"]
        B0 -->|yes| B1
        B1 -->|yes| BI_OK
        B1 -->|no| BI_BAD
        B0 -->|"no: simple_python, multiple,<br/>parallel, parallel_multiple"| B2
        B2 -->|no| B2_BAD
        B2 -->|yes| B3
        B3 -->|no| B3_BAD
        B3 -->|yes| B4
        B4 -->|no| B4_BAD
        B4 -->|yes| B_OK
    end

    subgraph W2C["When2Call: score_item"]
        W1{"parses and has<br/>at least one call?"}
        WY["called True"]
        WN["called False<br/>prose counts as no call"]
        WGOOD["right if category = tool_call<br/>over-calling if request_for_info<br/>or cannot_answer"]
        W1 -->|yes| WY --> WGOOD
        W1 -->|no| WN --> WGOOD
    end

    XN --> CI
    XY --> CI
    BI_OK --> CI
    BI_BAD --> CI
    B2_BAD --> CI
    B3_BAD --> CI
    B4_BAD --> CI
    B_OK --> CI
    WGOOD --> CI

    subgraph AGG["get_ci: one test, optionally some categories"]
        CI["per key: True/False to 1/0<br/>None skipped: not applicable<br/>error skipped: a reason, counted separately"]
        CI2["mean = share of 1s<br/>+ 95% bootstrap interval + n"]
        CI --> CI2
    end
```

## Every possible `scores` value

### xLAM held-out (`score_calls`)

| Case | `scores` |
| --- | --- |
| Correct | `{"parse_ok": true, "invalid_call": false, "name_match": true, "exact_match": true}` |
| Right tool, wrong value | `{"parse_ok": true, "invalid_call": false, "name_match": true, "exact_match": false}` |
| Invented a tool or an argument | `{"parse_ok": true, "invalid_call": true, "name_match": false, "exact_match": false}` |
| Not parsed | `{"parse_ok": false, "invalid_call": null, "name_match": false, "exact_match": false}` |

### BFCL (`score_bfcl`)

| Category | Case | `scores` |
| --- | --- | --- |
| simple_python, multiple, parallel, parallel_multiple | Correct | `{"parse_ok": true, "correct": true, "error": null}` |
| same | Not parsed | `{"parse_ok": false, "correct": false, "error": "parse_failed"}` |
| same | Wrong number of calls | `{"parse_ok": true, "correct": false, "error": "wrong_count"}` |
| same | Wrong function, argument or value | `{"parse_ok": true, "correct": false, "error": "no_match:calculate_triangle_area"}` |
| irrelevance | Empty call list | `{"parse_ok": true, "correct": true, "error": null}` |
| irrelevance | Prose (counts as no call) | `{"parse_ok": false, "correct": true, "error": null}` |
| irrelevance | Made a call | `{"parse_ok": true, "correct": false, "error": "called_when_irrelevant"}` |

### When2Call (`score_item`)

| Category | Case | `scores` |
| --- | --- | --- |
| tool_call | Called: right | `{"parse_ok": true, "called": true}` |
| tool_call | Didn't call: wrong | `{"parse_ok": true, "called": false}` |
| request_for_info, cannot_answer | Called: over-calling | `{"parse_ok": true, "called": true}` |
| request_for_info, cannot_answer | Empty call list: right | `{"parse_ok": true, "called": false}` |
| request_for_info, cannot_answer | Prose: counts as no call | `{"parse_ok": false, "called": false}` |

## What `get_ci` does with each key

| Key | Values | Becomes | Mean means | Filter |
| --- | --- | --- | --- | --- |
| `parse_ok` | true/false | 1/0 | share of valid answers | |
| `exact_match`, `name_match` | true/false | 1/0 | accuracy | |
| `invalid_call` | true/false/null | 1/0, null skipped | invented tools among parsed answers | |
| `correct` | true/false | 1/0 | BFCL accuracy | one BFCL category at a time |
| `error` | string/null | skipped | failure reasons, counted with `Counter` | |
| `called` | true/false | 1/0 | over-calling (request_for_info + cannot_answer), call rate (tool_call) | by category |

**Why:**
- **null is skipped:** for `invalid_call` it means there was no call to judge, not a valid call.
- **error is skipped:** it's a text reason, and as a number it would only be 1 − `correct`.
- **categories are filtered:** `correct` means opposite things in irrelevance and the other BFCL categories, and `called` is good or bad depending on the When2Call category.
