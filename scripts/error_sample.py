import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from eval_model import load_bfcl, load_yaml  # same folder: scripts/

# step 4.4: 30 random sft errors on bfcl, to tag by hand with one reason each, then counted
#   sample: writes reports/<model>_bfcl_errors.csv: question, tools offered, expected calls, the model's answer, the
#           scorer's error, and an empty "tag" column: open it in numbers / excel, fill "tag", save as csv
#   count:  reads the tagged csv back, checks every tag, writes the counts to reports/<model>_bfcl_errors.md
# usage: uv run python scripts/error_sample.py sample sft_xlam_s0_epoch4
#        uv run python scripts/error_sample.py count sft_xlam_s0_epoch4

REPO_ROOT = Path(__file__).resolve().parent.parent
TAGS = ["wrong tool", "missing argument", "wrong value", "broken JSON", "called when it shouldn't"]
N_ERRORS = 30
SEED = 0


def paths(model: str) -> tuple[Path, Path]:
    base = REPO_ROOT / "reports" / f"{model}_bfcl_errors"
    return base.with_suffix(".csv"), base.with_suffix(".md")


def sample(model: str, benchmarks: str):
    items = [json.loads(l) for l in (REPO_ROOT / "eval" / model / "items.jsonl").read_text().splitlines() if l.strip()]
    errors = sorted((r for r in items if r["test"] == "bfcl" and not r["scores"]["correct"]), key=lambda r: r["id"])
    if len(errors) < N_ERRORS:
        raise ValueError(f"Only {len(errors)} bfcl errors for {model}, need {N_ERRORS}")
    picked = random.Random(SEED).sample(errors, N_ERRORS)  # fixed seed: the same 30 every time
    questions = {q["id"]: q for q in load_bfcl(load_yaml(REPO_ROOT / benchmarks)["bfcl"])}

    csv_path, _ = paths(model)
    if csv_path.exists():
        raise FileExistsError(f"{csv_path} exists, maybe already tagged: move it away to sample again")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "scorer_error", "question", "tools", "expected", "answer", "tag"])
        for r in picked:
            q = questions[r["id"]]
            tools = ", ".join(t.get("name", "?") for t in q["tools"])
            expected = json.dumps(q["reference"], ensure_ascii=False) if q["reference"] is not None else "no call"
            w.writerow([r["id"], r["category"], r["scores"]["error"], q["query"], tools, expected, r["output"], ""])
    print(f"written to {csv_path}: fill the 'tag' column with one of: {'; '.join(TAGS)}")


def count(model: str):
    csv_path, md_path = paths(model)
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = [(r["id"], r["tag"]) for r in rows if r["tag"].strip() not in TAGS]
    if bad:
        raise ValueError(f"Untagged or unknown tags (expected one of {TAGS}): {bad}")
    counts = Counter(r["tag"].strip() for r in rows)
    lines = [f"# {model}: {len(rows)} BFCL errors, tagged by hand", "",
             f"A random sample (seed {SEED}) of the errors in `eval/{model}/items.jsonl`; tags in `{csv_path.name}`.", "",
             "| Reason | Count | Share |", "| --- | --- | --- |"]
    for tag, n in counts.most_common():
        lines.append(f"| {tag} | {n} | {n / len(rows):.0%} |")
    by_cat = Counter((r["category"], r["tag"].strip()) for r in rows)
    lines += ["", "By category:", "", "| Category | Reason | Count |", "| --- | --- | --- |"]
    lines += [f"| {c} | {t} | {n} |" for (c, t), n in sorted(by_cat.items())]
    md_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 4.4: sample bfcl errors to tag, then count the tags")
    parser.add_argument("command", choices=["sample", "count"])
    parser.add_argument("model", help="eval name, e.g. sft_xlam_s0_epoch4")
    parser.add_argument("--benchmarks", default="configs/eval/benchmarks.yaml")
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.model, args.benchmarks)
    else:
        count(args.model)
