import argparse
import json
import math
from pathlib import Path

import yaml

# step 4.1: the checkpoint to test, chosen on validation exact match alone (the tests stay closed until then)
# rule, fixed before looking: the last checkpoint, unless an earlier one is clearly better, i.e. ahead by more
#   than 2 standard errors of a share measured on n validation examples: 2 * sqrt(p (1 - p) / n)
# writes reports/<run>_checkpoint.md and prints what to do next
# usage: uv run python scripts/choose_checkpoint.py artifacts/runs/sft_xlam_s0

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: is the run folder synced?")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def choose(run_dir: Path) -> dict:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    every, total = cfg["train"]["checkpoint_every"], cfg["train"]["total_steps"]
    n_val = cfg.get("validation", {}).get("n_examples", 500)
    ckpt_steps = sorted({s for s in range(every, total + 1, every)} | {total})
    val = {r["step"]: r for r in read_jsonl(run_dir / "val.jsonl")}
    epoch_at = {r["step"]: r.get("epoch") for r in read_jsonl(run_dir / "log.jsonl")}

    rows = [{"step": s, "epoch": epoch_at.get(s), **val[s]} for s in ckpt_steps if s in val]
    if not rows:
        raise ValueError(f"No validation result at the checkpoint steps {ckpt_steps}: has the run reached one?")
    last = rows[-1]
    p = last["val_exact_match"]
    margin = 2 * math.sqrt(max(p * (1 - p), 1e-6) / n_val)
    better = [r for r in rows[:-1] if r["val_exact_match"] > p + margin]
    chosen = max(better, key=lambda r: r["val_exact_match"]) if better else last
    return {"rows": rows, "chosen": chosen, "margin": margin, "n_val": n_val, "complete": last["step"] == total, "cfg": cfg}


def report(run_dir: Path, result: dict) -> str:
    run = run_dir.name
    lines = [f"# {run}: which checkpoint to test", "",
             f"Validation exact match on the first {result['n_val']} rows of raw/val/, at each checkpoint "
             "(from `val.jsonl`). The tests were not opened to choose.", "",
             "| Step | Epoch | Val exact match | Val loss | Parse ok |", "| --- | --- | --- | --- | --- |"]
    for r in result["rows"]:
        epoch = f"{r['epoch']:.2f}" if r["epoch"] is not None else ""
        mark = " **chosen**" if r is result["chosen"] else ""
        lines.append(f"| {r['step']}{mark} | {epoch} | {r['val_exact_match']:.3f} | {r['val_loss']:.4f} | {r['val_parse_ok']:.3f} |")
    c, last = result["chosen"], result["rows"][-1]
    lines += ["", f"Rule (fixed before looking): the last checkpoint, unless an earlier one is ahead by more than "
              f"2 standard errors, here {result['margin']:.3f}."]
    if c is last:
        lines.append(f"No earlier checkpoint is ahead by that much: step {c['step']} is chosen.")
    else:
        lines.append(f"Step {c['step']} is ahead of the last checkpoint by {c['val_exact_match'] - last['val_exact_match']:.3f}: it is chosen.")
    if not result["complete"]:
        lines.append(f"\n**The run is not complete** (last checkpoint: step {last['step']} of {result['cfg']['train']['total_steps']}).")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Choose the checkpoint to test, on validation exact match")
    parser.add_argument("run_dir", help="e.g. artifacts/runs/sft_xlam_s0")
    args = parser.parse_args()
    run_dir = Path(args.run_dir) if Path(args.run_dir).is_absolute() else REPO_ROOT / args.run_dir

    result = choose(run_dir)
    text = report(run_dir, result)
    out = REPO_ROOT / "reports" / f"{run_dir.name}_checkpoint.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"written to {out}")

    step, every = result["chosen"]["step"], result["cfg"]["train"]["checkpoint_every"]
    name = f"{run_dir.name}_epoch{step // every}" if step % every == 0 else f"{run_dir.name}_step{step}"
    print(f"\nnext: add to configs/eval/models.yaml\n  - name: {name}\n    path: artifacts/export/{name}\n    revision: null")
    print(f"then: EXPORTS={run_dir.name}@{step} MODELS={name} ... scripts/vastai_run.sh (see compare.py's header)")
