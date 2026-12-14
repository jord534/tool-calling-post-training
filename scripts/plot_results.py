import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no window
import matplotlib.pyplot as plt

from compare import scores  # same folder: scripts/

# the readme's figure: share of right answers for b0, sft and ref, with 95% intervals, from eval/<model>/
# two panels on the same scale: a tool is needed (left), no call should be made (right), higher is always better
# usage: uv run --with matplotlib python scripts/plot_results.py --sft sft_xlam_s0_epoch4

REPO_ROOT = Path(__file__).resolve().parent.parent
COLORS = {"B0": "#b3b3b3", "SFT": "#257de0", "REF": "#f47230"}  # b0 in grey: it's the starting point, the comparison is sft vs ref
NAMES = {"B0": "B0: base model", "SFT": "SFT: ours", "REF": "REF: xLAM-1b-fc-r"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BAR, GAP = 0.25, 0.02

NEEDED = {
    "xlam_exact_match": "xLAM held-out\n(REF left out)",
    "bfcl_simple_python": "BFCL\nsimple",
    "bfcl_multiple": "BFCL\nmultiple",
    "bfcl_parallel": "BFCL\nparallel",
    "bfcl_parallel_multiple": "BFCL parallel\nmultiple",
}
NOT_NEEDED = {
    "bfcl_irrelevance": "BFCL\nirrelevance",
    "w2c_no_call": "When2Call\n(no call expected)",
}


def right_answers(result_dir: Path) -> dict:
    out = scores(str(result_dir))
    # over-calling is the share of wrong answers: we flip it so that higher is better everywhere
    over = out["w2c_over_calling"]
    lo, hi = over["ci95"]
    out["w2c_no_call"] = {"mean": 1 - over["mean"], "ci95": (1 - hi, 1 - lo)}
    return out


def draw_panel(ax, groups: dict, results: dict, title: str, label_all: bool):
    for x, key in enumerate(groups):
        # ref was very likely trained on the xlam rows: no bar for it there
        shown = [m for m in results if not (m == "REF" and key.startswith("xlam"))]
        for i, m in enumerate(shown):
            pos = x + (i - (len(shown) - 1) / 2) * (BAR + GAP)
            mean, (lo, hi) = 100 * results[m][key]["mean"], (100 * v for v in results[m][key]["ci95"])
            ax.bar(pos, mean, BAR, color=COLORS[m], zorder=2)
            ax.errorbar(pos, mean, yerr=[[mean - lo], [hi - mean]], color=INK, linewidth=1, capsize=2.5, zorder=3)
            if m == "SFT" or label_all:
                ax.text(pos, hi + 1.5, f"{mean:.1f}", ha="center", va="bottom", fontsize=9, color=INK,
                        fontweight="bold" if m == "SFT" else "normal",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})  # hides the grid behind the number
    ax.set_xticks(range(len(groups)), groups.values(), fontsize=9, color=INK)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=12)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.tick_params(axis="x", labelcolor=INK)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The readme's results figure, from eval/<model>/ folders")
    parser.add_argument("--b0", default="b0")
    parser.add_argument("--sft", required=True, help="the chosen checkpoint's eval name, e.g. sft_xlam_s0_epoch4")
    parser.add_argument("--ref", default="ref")
    parser.add_argument("--out", default="reports/results.png")
    args = parser.parse_args()

    results = {m: right_answers(REPO_ROOT / "eval" / name) for m, name in [("B0", args.b0), ("SFT", args.sft), ("REF", args.ref)]}

    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(11.5, 4.8), width_ratios=[len(NEEDED), len(NOT_NEEDED) + 0.5])
    draw_panel(left, NEEDED, results, "A tool is needed: SFT is close to REF", label_all=False)
    draw_panel(right, NOT_NEEDED, results, "No call is right: SFT calls anyway", label_all=True)
    left.set_ylim(0, 100)
    left.set_ylabel("right answers (%), with 95% intervals", fontsize=9, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in results]
    fig.legend(handles, [NAMES[m] for m in results], loc="upper left", bbox_to_anchor=(0.045, 1.0), ncols=3, frameon=False,
               fontsize=9.5, labelcolor=INK, handlelength=1, handleheight=1)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.5)
    out = REPO_ROOT / args.out
    fig.savefig(out, dpi=180, facecolor="white")
    print(f"written to {out}")
