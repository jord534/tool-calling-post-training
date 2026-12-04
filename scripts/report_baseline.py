import argparse
import json
from pathlib import Path

from tool_calling_post_training.evaluate import bootstrap_ci, get_ci, paired_ci

REPO_ROOT = Path(__file__).resolve().parent.parent

BFCL_CATEGORIES = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
W2C_NO_CALL = ["request_for_info", "cannot_answer"]  # calling is wrong on these
EXAMPLE_CHARS = 600  # longer answers are cut in the examples


#### LOADING
def load_items(result_dir: Path) -> list[dict]:
    path = result_dir / "items.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run eval_model.py first")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_metrics(result_dir: Path) -> dict:
    with open(result_dir / "metrics.json") as f:
        return json.load(f)
####


#### FORMATTING: shares as percentages
def fmt(ci: dict) -> str:
    lo, hi = ci["ci95"]
    return f"{100 * ci['mean']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def fmt_diff(d: dict) -> str:
    lo, hi = d["ci95"]
    flag = "" if lo <= 0 <= hi else " *"  # interval excludes 0
    return f"{100 * d['diff']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]{flag}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines
####


#### NO-CALL SPLIT: what the model does when it shouldn't call
def no_call_split(items: list[dict], test: str, categories: list[str]) -> dict:
    # each answer is exactly one of: a call, an empty call list, or not parsed (prose or broken json)
    rows = [r["scores"] for r in items if r["test"] == test and r["category"] in categories]
    if not rows:
        raise ValueError(f"No items for {test}, categories {categories}")
    if test == "bfcl":
        # irrelevance: correct = no call, parse_ok = valid json
        called = [float(not s["correct"]) for s in rows]
        empty = [float(s["parse_ok"] and s["correct"]) for s in rows]
    else:
        called = [float(s["called"]) for s in rows]
        empty = [float(s["parse_ok"] and not s["called"]) for s in rows]
    not_parsed = [float(not s["parse_ok"]) for s in rows]
    return {"called": bootstrap_ci(called), "empty list": bootstrap_ci(empty), "not parsed": bootstrap_ci(not_parsed)}
####


#### EXAMPLES: one b0 answer per typical case, first by id so the choice is fixed
EXAMPLE_CASES = [
    ("xLAM held-out, exact match", lambda r: r["test"] == "xlam_test" and r["scores"]["exact_match"]),
    ("xLAM held-out, not parsed", lambda r: r["test"] == "xlam_test" and not r["scores"]["parse_ok"]),
    ("BFCL simple_python, wrong call", lambda r: r["test"] == "bfcl" and r["category"] == "simple_python"
        and r["scores"]["parse_ok"] and not r["scores"]["correct"]),
    ("BFCL irrelevance, called anyway", lambda r: r["test"] == "bfcl" and r["category"] == "irrelevance"
        and not r["scores"]["correct"]),
    ("When2Call cannot_answer, called anyway", lambda r: r["test"] == "when2call" and r["category"] == "cannot_answer"
        and r["scores"]["called"]),
]


def examples(items: list[dict]) -> list[str]:
    lines = []
    for title, match in EXAMPLE_CASES:
        found = sorted((r for r in items if match(r)), key=lambda r: str(r["id"]))
        if not found:
            lines += [f"**{title}:** no such answer.", ""]
            continue
        r = found[0]
        text = r["output"] if len(r["output"]) <= EXAMPLE_CHARS else r["output"][:EXAMPLE_CHARS] + " [...]"
        lines += [f"**{title}** (id `{r['id']}`, scores `{json.dumps(r['scores'])}`)", "", "````text", text, "````", ""]
    return lines
####


#### REPORT
def build_report(b0_dir: Path, ref_dir: Path) -> str:
    b0_items = load_items(b0_dir)
    ref_items = load_items(ref_dir)
    meta = {"B0": load_metrics(b0_dir), "REF": load_metrics(ref_dir)}
    b0, ref = str(b0_dir), str(ref_dir)

    out = ["# Baselines: B0 and REF", ""]
    out += ["Values are percentages with 95% bootstrap intervals (1,000 resamples of items, seed 0).",
            "REF − B0 is paired: both models on the same resampled items. `*` = interval excludes 0.", ""]

    # setup
    rows = []
    for name, m in meta.items():
        rows.append([name, f"`{m['model']['path']}`", f"`{str(m['model']['revision'])[:8]}`",
                     f"`{json.dumps(m['decoding'])}`", m["device"], m["created_at"][:10]])
    out += ["## Setup", ""] + table(["Model", "Path", "Revision", "Decoding", "Device", "Date"], rows)
    bench = meta["B0"]["benchmarks"]
    out += ["", f"BFCL at `{bench['bfcl_commit'][:8]}`, When2Call at `{bench['when2call_commit'][:8]}`, "
                f"xLAM cache `{bench['xlam_cache']}`.", ""]

    # xlam held-out: b0 only
    xlam = get_ci(b0, "xlam_test")
    rows = [[key, str(xlam[key]["n"]), fmt(xlam[key])] for key in ["exact_match", "name_match", "parse_ok", "invalid_call"]]
    out += ["## xLAM held-out (2,000)", "",
            "B0 only: REF was trained on these rows. `invalid_call` is over parsed answers only.", ""]
    out += table(["Score", "n", "B0"], rows) + [""]

    # bfcl: accuracy and parse_ok per category
    rows = []
    for cat in BFCL_CATEGORIES:
        b0_ci, ref_ci = get_ci(b0, "bfcl", [cat]), get_ci(ref, "bfcl", [cat])
        rows.append([cat, str(b0_ci["correct"]["n"]),
                     fmt(b0_ci["correct"]), fmt(ref_ci["correct"]), fmt_diff(paired_ci(ref, b0, "bfcl", "correct", [cat])),
                     fmt(b0_ci["parse_ok"]), fmt(ref_ci["parse_ok"])])
    out += ["## BFCL non-live", "", "Accuracy: irrelevance counts an answer correct when it makes no call.", ""]
    out += table(["Category", "n", "B0 accuracy", "REF accuracy", "REF − B0", "B0 parse_ok", "REF parse_ok"], rows) + [""]

    # when2call
    rows = []
    for label, cats in [("over-calling (lower is better)", W2C_NO_CALL), ("  request_for_info", ["request_for_info"]),
                        ("  cannot_answer", ["cannot_answer"]), ("call rate on tool_call (higher is better)", ["tool_call"])]:
        b0_ci, ref_ci = get_ci(b0, "when2call", cats), get_ci(ref, "when2call", cats)
        rows.append([label, str(b0_ci["called"]["n"]), fmt(b0_ci["called"]), fmt(ref_ci["called"]),
                     fmt_diff(paired_ci(ref, b0, "when2call", "called", cats)),
                     fmt(b0_ci["parse_ok"]), fmt(ref_ci["parse_ok"])])
    out += ["## When2Call (3,652)", "", "Called = the answer parses and has at least one call.", ""]
    out += table(["Score", "n", "B0", "REF", "REF − B0", "B0 parse_ok", "REF parse_ok"], rows) + [""]

    # what each model does when it shouldn't call
    rows = []
    for label, test, cats in [("BFCL irrelevance", "bfcl", ["irrelevance"]), ("When2Call no-call items", "when2call", W2C_NO_CALL)]:
        for name, items in [("B0", b0_items), ("REF", ref_items)]:
            split = no_call_split(items, test, cats)
            rows.append([label, name] + [fmt(split[k]) for k in ["called", "empty list", "not parsed"]])
    out += ["## When no call is right: called, empty list, or not parsed", "",
            "An unparsed answer (prose, or broken JSON) counts as no call, so it scores as restraint. "
            "This split shows how much of the restraint is the empty list the prompt asks for.", ""]
    out += table(["Test", "Model", "Called", "Empty list", "Not parsed"], rows) + [""]

    out += ["## Example answers from B0", ""] + examples(b0_items)
    return "\n".join(out)
####


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Intervals for B0 and REF, written to reports/baseline.md")
    parser.add_argument("--b0", default="eval/b0", help="B0's result folder")
    parser.add_argument("--ref", default="eval/ref", help="REF's result folder")
    parser.add_argument("--out", default="reports/baseline.md")
    args = parser.parse_args()

    report = build_report(REPO_ROOT / args.b0, REPO_ROOT / args.ref)
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report + "\n", encoding="utf-8")
    print(f"written to {out_path}")