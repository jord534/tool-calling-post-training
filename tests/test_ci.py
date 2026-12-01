import json
import math
import random

import pytest

from tool_calling_post_training.evaluate import bootstrap_ci, get_ci, paired_ci


#### HELPERS
def write_items(folder, rows):
    # a fake eval/<model>/ folder with an items.jsonl, one line per row
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "items.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return str(folder)


def xlam_row(i, exact, parsed=True):
    # one xlam item; an unparsed answer has invalid_call None
    return {
        "test": "xlam_test", "category": "xlam", "id": str(i),
        "scores": {"parse_ok": parsed, "invalid_call": False if parsed else None,
                   "name_match": exact, "exact_match": exact},
    }
####


#### BOOTSTRAP ALONE
def test_all_ones_and_all_zeros():
    # no variation: the interval collapses on the mean
    assert bootstrap_ci([1.0] * 50) == {"mean": 1.0, "ci95": (1.0, 1.0), "n": 50}
    assert bootstrap_ci([0.0] * 50)["ci95"] == (0.0, 0.0)


def test_width_matches_the_formula():
    # for a share p over n items, the 95% interval is about p +/- 1.96 * sqrt(p (1 - p) / n)
    values = [1.0] * 300 + [0.0] * 700                     # p = 0.3, n = 1000
    result = bootstrap_ci(values)
    lo, hi = result["ci95"]
    expected_half_width = 1.96 * math.sqrt(0.3 * 0.7 / 1000)  # ~0.028
    assert result["mean"] == pytest.approx(0.3)
    assert lo < 0.3 < hi
    assert (hi - lo) / 2 == pytest.approx(expected_half_width, rel=0.15)


def test_same_seed_same_interval():
    values = [1.0, 0.0, 1.0, 1.0, 0.0] * 20
    assert bootstrap_ci(values, seed=0) == bootstrap_ci(values, seed=0)


def test_coverage_is_about_95_percent():
    # draw many test sets from a known p: about 95% of their intervals must contain p
    rng = random.Random(1)
    p, n, trials = 0.3, 200, 200
    hits = 0
    for t in range(trials):
        values = [1.0 if rng.random() < p else 0.0 for _ in range(n)]
        lo, hi = bootstrap_ci(values, seed=t)["ci95"]
        hits += lo <= p <= hi
    assert 0.90 <= hits / trials <= 0.99
####


#### GET_CI
def test_get_ci_reads_skips_and_filters(tmp_path):
    rows = [xlam_row(i, exact=(i % 2 == 0)) for i in range(8)]   # 8 parsed, half exact
    rows += [xlam_row(100 + i, exact=False, parsed=False) for i in range(2)]   # 2 unparsed
    rows += [{"test": "bfcl", "category": "irrelevance", "id": "b1",
              "scores": {"parse_ok": True, "correct": True, "error": None}},
             {"test": "bfcl", "category": "simple_python", "id": "b2",
              "scores": {"parse_ok": True, "correct": False, "error": "no_match:f"}}]
    folder = write_items(tmp_path / "m", rows)

    xlam = get_ci(folder, "xlam_test")
    assert xlam["exact_match"]["n"] == 10                   # unparsed answers count, as 0
    assert xlam["exact_match"]["mean"] == pytest.approx(4 / 10)
    assert xlam["invalid_call"]["n"] == 8                   # None skipped: only parsed answers

    bfcl = get_ci(folder, "bfcl", ["simple_python"])
    assert "error" not in bfcl                              # a reason, not a score
    assert bfcl["correct"]["n"] == 1                        # irrelevance filtered out
    assert bfcl["correct"]["mean"] == 0.0


def test_get_ci_errors(tmp_path):
    folder = write_items(tmp_path / "m", [xlam_row(0, True)])
    with pytest.raises(ValueError):
        get_ci(folder, "BFCL")                              # wrong name: must not return {}
    with pytest.raises(FileNotFoundError):
        get_ci(str(tmp_path / "missing"), "xlam_test")
####


#### PAIRED_CI
def test_paired_same_model_gives_zero(tmp_path):
    rows = [xlam_row(i, exact=(i % 3 == 0)) for i in range(60)]
    a = write_items(tmp_path / "a", rows)
    b = write_items(tmp_path / "b", list(reversed(rows)))    # same items, another order
    result = paired_ci(a, b, "xlam_test", "exact_match")
    assert result["diff"] == 0.0
    assert result["ci95"] == (0.0, 0.0)
    assert result["n"] == 60


def test_paired_detects_a_real_gain(tmp_path):
    # model a fixes 100 of b's 1000 items and breaks none: +10 points, interval well above 0
    b_rows = [xlam_row(i, exact=(i < 400)) for i in range(1000)]
    a_rows = [xlam_row(i, exact=(i < 500)) for i in range(1000)]
    result = paired_ci(write_items(tmp_path / "a", a_rows), write_items(tmp_path / "b", b_rows),
                       "xlam_test", "exact_match")
    assert result["diff"] == pytest.approx(0.10)
    lo, hi = result["ci95"]
    assert 0 < lo < 0.10 < hi
####
