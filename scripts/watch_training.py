import argparse
import json
import math
from pathlib import Path

import matplotlib

# live curves of a training run from its log.jsonl (and val.jsonl): loss, validation exact match, learning rate vs step
# the mac's copy of the run folder is refreshed by vastai_run.sh every 2 min; this re-reads it every --every seconds
# usage: uv run --with matplotlib python scripts/watch_training.py artifacts/runs/sft_xlam_s0
#        add --png curves.png to write a file instead of opening a window (no screen, or to share)

REPO_ROOT = Path(__file__).resolve().parent.parent


#### READING
def read_jsonl(path: Path) -> list[dict]:
    # every complete line; the last one may be half-written while the file is being copied
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def moving_average(values: list[float], window: int) -> list[float]:
    # mean of the last `window` values at each point: the trend under the noisy per-step loss
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def epoch_starts(rows: list[dict]) -> list[int]:
    # first step of epochs 2, 3, ...: where the integer part of "epoch" goes up
    starts, last = [], None
    for r in rows:
        e = math.floor(r.get("epoch", 0))
        if last is not None and e > last:
            starts.append(r["step"])
        last = e
    return starts
####


#### DRAWING
def draw(fig, ax_loss, ax_em, ax_lr, run_dir: Path, window: int, val_n: int):
    logs = read_jsonl(run_dir / "log.jsonl")
    vals = read_jsonl(run_dir / "val.jsonl")
    for ax in (ax_loss, ax_em, ax_lr):
        ax.clear()
    if not logs:
        ax_loss.set_title(f"{run_dir.name}: no log.jsonl yet")
        return

    steps = [r["step"] for r in logs]
    losses = [r["loss"] for r in logs]
    ax_loss.plot(steps, losses, color="#9db7d5", linewidth=0.8, label="train loss (per step)")
    ax_loss.plot(steps, moving_average(losses, window), color="#1f5fa8", linewidth=1.8, label=f"train loss ({window}-step mean)")
    if vals:
        ax_loss.plot([v["step"] for v in vals], [v["val_loss"] for v in vals], "o-", color="#c4501b",
                     markersize=4, linewidth=1.2, label="validation loss")
    ax_loss.set_yscale("log")  # the loss drops by 100x: a linear scale would flatten everything after the start
    ax_loss.set_ylabel("loss (log scale)")
    ax_loss.legend(loc="upper right", fontsize=8)
    ax_loss.grid(True, which="both", alpha=0.3)

    if vals:
        # exact match with its 95% interval (normal approximation on val_n examples): two points closer than the band overlap
        em_rows = [v for v in vals if "val_exact_match" in v]
        em_steps = [v["step"] for v in em_rows]
        em = [v["val_exact_match"] for v in em_rows]
        half = [1.96 * math.sqrt(p * (1 - p) / val_n) for p in em]
        ax_em.fill_between(em_steps, [p - h for p, h in zip(em, half)], [p + h for p, h in zip(em, half)],
                           color="#c4501b", alpha=0.15, linewidth=0, label=f"95% interval (n={val_n})")
        ax_em.plot(em_steps, em, "o-", color="#c4501b", markersize=4, linewidth=1.2, label="val exact match")
        if any("val_parse_ok" in v for v in em_rows):
            ax_em.plot(em_steps, [v.get("val_parse_ok", float("nan")) for v in em_rows], "s--", color="#7a7a7a",
                       markersize=3, linewidth=1, label="val parse ok")
        ax_em.legend(loc="lower right", fontsize=8)
    ax_em.set_ylabel("validation")
    ax_em.grid(True, alpha=0.3)

    ax_lr.plot(steps, [r["lr"] for r in logs], color="#2e7d32", linewidth=1.5)
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("step")
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_lr.grid(True, alpha=0.3)

    for s in epoch_starts(logs):  # dashed line at each new epoch, on both panels
        for ax in (ax_loss, ax_em, ax_lr):
            ax.axvline(s, color="grey", linestyle="--", linewidth=0.8)

    last = logs[-1]
    title = f"{run_dir.name}: step {last['step']}, epoch {last.get('epoch', 0):.2f}, loss {last['loss']:.4f}"
    if vals:
        title += f" | val exact match {vals[-1].get('val_exact_match', float('nan')):.3f} at step {vals[-1]['step']}"
    ax_loss.set_title(title, fontsize=10)
    fig.tight_layout()
####


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live loss and learning-rate curves of a training run")
    parser.add_argument("run_dir", help="the run folder, e.g. artifacts/runs/sft_xlam_s0")
    parser.add_argument("--every", type=int, default=30, help="seconds between refreshes")
    parser.add_argument("--window", type=int, default=50, help="steps in the moving average")
    parser.add_argument("--val-n", type=int, default=500, help="validation examples behind exact match, for the interval")
    parser.add_argument("--png", default=None, help="write this image (once) instead of opening a window")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"{run_dir} does not exist: check the run name")

    if args.png:
        matplotlib.use("Agg")  # no window
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_em, ax_lr) = plt.subplots(3, 1, sharex=True, figsize=(10, 9), height_ratios=[2, 1.2, 1])
    if args.png:
        draw(fig, ax_loss, ax_em, ax_lr, run_dir, args.window, args.val_n)
        fig.savefig(args.png, dpi=150)
        print(f"written to {args.png}")
    else:
        plt.ion()
        while plt.fignum_exists(fig.number):  # closing the window stops the script
            draw(fig, ax_loss, ax_em, ax_lr, run_dir, args.window, args.val_n)
            plt.pause(args.every)